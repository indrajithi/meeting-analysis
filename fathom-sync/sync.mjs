#!/usr/bin/env node
// Unattended Fathom archive: for every meeting in a manifest, saves
//   meetings/<YYYY-MM-DD> <Title>/{audio.mp3, transcript.txt, meta.json}
// then rebuilds meetings/INDEX.md and meetings/index.json.
//
// The video is downloaded through the web app's own "Download Video" menu,
// converted to mono MP3, and the video file is deleted. Anything already
// complete is skipped, so the script is safe to re-run.
//
// Usage:
//   node sync.mjs <manifest.json> [--show] [--limit N] [--only <substring>]
//   node sync.mjs --index            rebuild the index only
//
// Manifest: [{ "title", "date": "YYYY-MM-DD", "duration_mins"?, "share_url"? , "call_url"?,
//              "message_id"? }, ...]   (share_url or call_url is required)
//
// Sign-in is shared with fathom-audio.mjs (`node fathom-audio.mjs login`).

import { chromium } from 'playwright';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PROFILE_DIR = path.join(os.homedir(), '.fathom-sync', 'profile');
const SESSION_FILE = path.join(os.homedir(), '.fathom-sync', 'session.json');
const WORKERS = Number(process.argv[process.argv.indexOf('--workers') + 1]) || 1;
const RETRY_DENIED = process.argv.includes('--retry-denied');
const MEET_DIR = path.resolve(import.meta.dirname, '..', 'meetings');

const clean = (s) =>
  s.replace(/[\[\]]/g, '').replace(/[\/\\:*?"<>|]/g, '-').replace(/\s+/g, ' ').replace(/^[\s.-]+|[\s.-]+$/g, '');

const readMeta = (dir) => {
  try { return JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8')); } catch { return null; }
};

const claimedDirs = new Set();

// Find the folder that already belongs to this meeting, or pick a fresh name.
function folderFor(m) {
  fs.mkdirSync(MEET_DIR, { recursive: true });
  const key = m.share_token || m.call_id;
  for (const name of fs.readdirSync(MEET_DIR)) {
    const meta = readMeta(path.join(MEET_DIR, name));
    if (meta && key && (meta.share_token === key || meta.call_id === key)) { claimedDirs.add(path.join(MEET_DIR, name)); return path.join(MEET_DIR, name); }
  }
  const base = `${m.date} ${clean(m.title)}`;
  let dir = path.join(MEET_DIR, base);
  for (let n = 2; (fs.existsSync(dir) && readMeta(dir)) || claimedDirs.has(dir); n++) dir = path.join(MEET_DIR, `${base} (${n})`);
  claimedDirs.add(dir);
  return dir;
}

function openBrowser(headless) {
  fs.mkdirSync(PROFILE_DIR, { recursive: true });
  return chromium.launchPersistentContext(PROFILE_DIR, {
    channel: 'chrome',
    headless,
    acceptDownloads: true,
    viewport: { width: 1400, height: 900 },
    permissions: ['clipboard-read', 'clipboard-write'],
  });
}

// The browser has one clipboard shared by every tab, so the copy-and-read step
// runs one tab at a time, and the result is checked against the call id.
let clipboardTurn = Promise.resolve();
const withClipboard = (fn) => {
  const run = clipboardTurn.then(fn, fn);
  clipboardTurn = run.catch(() => {});
  return run;
};

async function grabTranscript(page, callId) {
  await page.getByRole('button', { name: 'Transcript', exact: true }).click({ timeout: 30_000 });
  const copy = page.getByRole('button', { name: 'Copy Transcript' });
  await copy.waitFor({ timeout: 30_000 });
  const text = await withClipboard(async () => {
    await page.bringToFront(); // clipboard access needs the focused tab
    for (let attempt = 0; attempt < 3; attempt++) {
      await page.evaluate(() => navigator.clipboard.writeText('')).catch(() => {});
      await copy.click();
      await page.waitForTimeout(800);
      const t = await page.evaluate(() => navigator.clipboard.readText()).catch(() => '');
      // The copied text starts with a header that links to this call's id.
      if (t.length > 100 && (!callId || t.slice(0, 600).includes(`/calls/${callId}`))) return t;
    }
    return '';
  });
  if (text) return { text, source: 'copy-button' };
  // Fallback: the rendered transcript panel (no timestamps).
  return { text: await page.locator('main').innerText(), source: 'page-text' };
}

async function downloadAudio(page, audioPath) {
  const menuButton = page.locator('page-call-detail-share-menu + button');
  await menuButton.waitFor({ timeout: 60_000 });
  await menuButton.hover(); // the menu opens on hover, not click
  const item = page.getByText('Download Video', { exact: true });
  await item.waitFor({ timeout: 15_000 });
  const [download] = await Promise.all([
    page.waitForEvent('download', { timeout: 180_000 }),
    item.click(),
  ]);
  const video = path.join(os.tmpdir(), `fathom-${Date.now()}-${Math.random().toString(36).slice(2, 8)}-${download.suggestedFilename()}`);
  await download.saveAs(video);
  try {
    // Mono 64 kbps is plenty for speech (~30 MB per hour).
    execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-i', video,
      '-vn', '-ac', '1', '-c:a', 'libmp3lame', '-b:a', '64k', audioPath], { stdio: 'inherit' });
  } finally {
    fs.rmSync(video, { force: true });
  }
}

// Fallback when the menu download is unavailable: fetch the same HLS stream the
// player uses, with the signed-in session (the request context shares the
// browser's cookies and is not bound by the page's content-security policy),
// then join the segments and extract the audio.
async function streamAudio(ctx, callId, audioPath) {
  const headers = { Referer: `https://fathom.video/calls/${callId}` };
  const playlistUrl = `https://fathom.video/calls/${callId}/video.m3u8`;
  const res = await ctx.request.get(playlistUrl, { headers });
  if (!res.ok()) throw new Error(`playlist HTTP ${res.status()}`);
  // Parse the playlist. A segment may be a byte range of a larger file
  // (#EXT-X-BYTERANGE:<length>[@<offset>]); those need a real Range header,
  // and the range/rsig query parameters the server adds must be dropped. An
  // #EXT-X-MAP line means fMP4: fetch its (also byte-ranged) init segment first.
  const playlistText = await res.text();
  const segments = [];
  let pendingRange = null;
  let prevEnd = 0;
  const mapMatch = playlistText.match(/#EXT-X-MAP:URI="([^"]+)"(?:,BYTERANGE=(\d+)@(\d+))?/);
  if (mapMatch) {
    const [, uri, len, off] = mapMatch;
    const u = new URL(uri, playlistUrl);
    const range = len ? `bytes=${off}-${Number(off) + Number(len) - 1}` : null;
    segments.push({ url: u.toString(), range, isInit: true });
  }
  for (const raw of playlistText.split('\n')) {
    const l = raw.trim();
    if (l.startsWith('#EXT-X-BYTERANGE:')) {
      const [len, off] = l.slice('#EXT-X-BYTERANGE:'.length).split('@').map(Number);
      const start = Number.isFinite(off) ? off : prevEnd;
      pendingRange = `bytes=${start}-${start + len - 1}`;
      prevEnd = start + len;
    } else if (l && !l.startsWith('#')) {
      const u = new URL(l, playlistUrl);
      if (pendingRange) { u.searchParams.delete('range'); u.searchParams.delete('rsig'); }
      segments.push({ url: u.toString(), range: pendingRange });
      pendingRange = null;
    }
  }
  if (segments.length === 0) throw new Error('playlist has no segments');
  const isFmp4 = Boolean(mapMatch);

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'fathom-stream-'));
  try {
    let next = 0;
    let done = 0;
    const worker = async () => {
      for (;;) {
        const i = next++;
        if (i >= segments.length) return;
        let lastErr;
        for (let attempt = 1; attempt <= 5; attempt++) {
          try {
            const seg = segments[i];
            const r = await ctx.request.get(seg.url, { headers: seg.range ? { ...headers, Range: seg.range } : headers, timeout: 90_000 });
            if (!r.ok()) throw new Error(`HTTP ${r.status()}`); // 200 and 206 are both ok
            fs.writeFileSync(path.join(tmp, String(i).padStart(5, '0') + '.ts'), await r.body());
            lastErr = null;
            break;
          } catch (e) { lastErr = e; await new Promise((r2) => setTimeout(r2, 1000 * attempt)); }
        }
        if (lastErr) throw new Error(`segment ${i + 1}/${segments.length}: ${lastErr.message.split('\n')[0]}`);
        if (++done % 100 === 0) console.log(`      ${done}/${segments.length} segments`);
      }
    };
    await Promise.all(Array.from({ length: 6 }, worker));

    // fMP4 and TS both concatenate in playlist order into one valid container;
    // the extension just needs to match what ffmpeg will sniff.
    const joined = path.join(tmp, isFmp4 ? 'all.m4a' : 'all.ts');
    const out = fs.openSync(joined, 'w');
    for (let i = 0; i < segments.length; i++) fs.writeSync(out, fs.readFileSync(path.join(tmp, String(i).padStart(5, '0') + '.ts')));
    fs.closeSync(out);
    execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-i', joined,
      '-vn', '-ac', '1', '-c:a', 'libmp3lame', '-b:a', '64k', audioPath], { stdio: 'inherit' });
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

async function processMeetingBrowser(ctx, m) {
  const dir = m.dir ?? folderFor(m);
  const audioPath = path.join(dir, 'audio.mp3');
  const transcriptPath = path.join(dir, 'transcript.txt');
  if (readMeta(dir)?.no_access && !RETRY_DENIED) {
    console.log(`skip  ${path.basename(dir)} (no access; use --retry-denied to try again)`);
    return true;
  }
  const needAudio = !fs.existsSync(audioPath);
  const needTranscript = !fs.existsSync(transcriptPath);
  if (!needAudio && !needTranscript) {
    console.log(`skip  ${path.basename(dir)} (complete)`);
    return true;
  }
  fs.mkdirSync(dir, { recursive: true });

  const page = await ctx.newPage();
  const errors = [];
  try {
    const url = new URL(m.call_url || m.share_url);
    if (url.pathname.startsWith('/calls/')) url.searchParams.set('forceWeb', 'true');
    await page.goto(url.toString(), { waitUntil: 'domcontentloaded' });
    await page.waitForLoadState('load', { timeout: 30_000 }).catch(() => {});
    if (/sign_in/.test(page.url())) throw new Error('Not signed in. Run: node fathom-audio.mjs login');

    // A share link resolves to the call page for signed-in team members.
    await page.waitForURL(/\/calls\/\d+/, { timeout: 20_000 }).catch(() => {});
    const callId = page.url().match(/\/calls\/(\d+)/)?.[1] ?? m.call_id ?? null;
    // Share links pass through an "open in desktop app" page; always land on the web view.
    if (callId && new URL(page.url()).pathname !== `/calls/${callId}`) {
      await page.goto(`https://fathom.video/calls/${callId}?forceWeb=true`, { waitUntil: 'domcontentloaded' });
    }

    const denied = await page.getByText(/You Need Permission/i).first()
      .waitFor({ timeout: 5_000 }).then(() => true).catch(() => false);
    if (denied) {
      const meta = {
        title: m.title, date: m.date, duration_mins: m.duration_mins ?? null, meeting_type: m.meeting_type ?? null,
        call_id: callId, call_url: callId ? `https://fathom.video/calls/${callId}` : null,
        share_token: m.share_token ?? null, email_message_id: m.message_id ?? null,
        no_access: true, files: { audio: null, transcript: null }, errors: [], synced_at: new Date().toISOString(),
      };
      fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta, null, 2) + '\n');
      console.log(`deny  ${path.basename(dir)} (Fathom: You Need Permission)`);
      return true;
    }

    if (needTranscript) {
      try {
        const { text, source } = await grabTranscript(page, callId).catch(async () => {
          await page.reload({ waitUntil: 'domcontentloaded' }); // slow hydrate: retry once
          return grabTranscript(page, callId);
        });
        fs.writeFileSync(transcriptPath, text);
        console.log(`text  ${path.basename(dir)} (${source}, ${text.length} chars)`);
      } catch (e) { errors.push(`transcript: ${e.message.split('\n')[0]}`); }
    }
    let audioMethod = readMeta(dir)?.audio_method ?? null;
    if (needAudio) {
      console.log(`down  ${path.basename(dir)}`);
      try {
        await downloadAudio(page, audioPath);
        audioMethod = 'menu';
      } catch (e1) {
        const why = e1.message.split('\n')[0];
        console.log(`      menu download unavailable (${why}); trying the stream`);
        fs.rmSync(audioPath, { force: true });
        try {
          if (!callId) throw new Error('no call id resolved');
          await streamAudio(ctx, callId, audioPath);
          audioMethod = 'stream';
        } catch (e2) {
          fs.rmSync(audioPath, { force: true });
          errors.push(`audio: menu: ${why}; stream: ${e2.message.split('\n')[0]}`);
        }
      }
    }

    const meta = {
      title: m.title,
      date: m.date,
      duration_mins: m.duration_mins ?? null,
      meeting_type: m.meeting_type ?? null,
      audio_method: audioMethod,
      call_id: callId,
      call_url: callId ? `https://fathom.video/calls/${callId}` : null,
      share_token: m.share_token ?? null,
      email_message_id: m.message_id ?? null,
      files: {
        audio: fs.existsSync(audioPath) ? 'audio.mp3' : null,
        transcript: fs.existsSync(transcriptPath) ? 'transcript.txt' : null,
      },
      errors,
      synced_at: new Date().toISOString(),
    };
    fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta, null, 2) + '\n');
    console.log(`${errors.length ? 'part ' : 'done '} ${path.basename(dir)}${errors.length ? '  ! ' + errors.join('; ') : ''}`);
    return errors.length === 0;
  } finally {
    await page.close();
  }
}

// Fathom serves two different stream containers under the same video.m3u8
// playlist shape:
//  - Most calls: plain MPEG-TS segments (.ts), fetched and concatenated as-is,
//    with the final segment sometimes a #EXT-X-BYTERANGE of a larger file.
//  - Some calls (seen on audio-only recordings): fragmented MP4 (CMAF), where
//    every segment is a #EXT-X-BYTERANGE slice of ONE underlying .m4a file,
//    preceded by an #EXT-X-MAP init segment (ftyp+moov) that must be fetched
//    and prepended before the first media fragment. ffmpeg reads the
//    concatenation of init + fragments directly; no demuxer step is needed.
// Both cases need the query-string `range`/`rsig` params removed and sent as a
// real HTTP Range header instead - the signed URL rejects them as query params.
//
// Primary path overall: plain authenticated requests (no page rendering), so
// it is unaffected by tab throttling when several meetings run at once.
//  1. Gate: the call page only carries the call's data (copyTranscriptUrl) for
//     recordings the signed-in user may open; otherwise the app shows
//     "You Need Permission". Those are recorded as no_access and never fetched.
//  2. Transcript: the endpoint behind the "Copy Transcript" button.
//  3. Audio: the HLS stream the player uses.
// Anything that fails falls back to the browser flow above.
async function processMeeting(ctx, m) {
  const dir = m.dir ?? folderFor(m);
  m.dir = dir;
  const audioPath = path.join(dir, 'audio.mp3');
  const transcriptPath = path.join(dir, 'transcript.txt');
  const prior = readMeta(dir);
  if (prior?.no_access && !RETRY_DENIED) {
    console.log(`skip  ${path.basename(dir)} (no access; use --retry-denied to try again)`);
    return true;
  }
  const needAudio = !fs.existsSync(audioPath);
  const needTranscript = !fs.existsSync(transcriptPath);
  if (!needAudio && !needTranscript) {
    if (!prior) { // backfill meta.json for a folder completed before this field existed
      fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify({
        title: m.title, date: m.date, duration_mins: m.duration_mins ?? null, meeting_type: m.meeting_type ?? null,
        call_id: m.call_id ?? null, call_url: m.call_url ?? (m.call_id ? `https://fathom.video/calls/${m.call_id}` : null),
        share_token: m.share_token ?? null, email_message_id: m.message_id ?? null,
        files: { audio: 'audio.mp3', transcript: 'transcript.txt' }, errors: [],
        synced_at: new Date().toISOString(), note: 'backfilled: files existed before meta.json tracking',
      }, null, 2) + '\n');
    }
    console.log(`skip  ${path.basename(dir)} (complete)`);
    return true;
  }
  fs.mkdirSync(dir, { recursive: true });

  const errors = [];
  let callId = m.call_id ?? prior?.call_id ?? null;
  const base = {
    title: m.title, date: m.date, duration_mins: m.duration_mins ?? null, meeting_type: m.meeting_type ?? null,
    share_token: m.share_token ?? null, email_message_id: m.message_id ?? null,
  };
  try {
    if (!callId) {
      const r = await ctx.request.get(m.share_url, { timeout: 60_000 });
      callId = r.url().match(/\/calls\/(\d+)/)?.[1] ?? null;
      if (!callId) throw new Error(`share link did not resolve to a call (${new URL(r.url()).pathname})`);
    }
    const pageRes = await ctx.request.get(`https://fathom.video/calls/${callId}?forceWeb=true`, { timeout: 60_000 });
    if (!pageRes.ok()) throw new Error(`call page HTTP ${pageRes.status()}`);
    if (/sign_in/.test(pageRes.url())) throw new Error('Not signed in. Run: node fathom-audio.mjs login');
    const html = await pageRes.text();
    if (!html.includes('copyTranscriptUrl')) {
      const meta = { ...base, call_id: callId, call_url: `https://fathom.video/calls/${callId}`, no_access: true,
        files: { audio: null, transcript: null }, errors: [], synced_at: new Date().toISOString() };
      fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta, null, 2) + '\n');
      console.log(`deny  ${path.basename(dir)} (no permission to open this recording)`);
      return true;
    }

    const headers = { Referer: `https://fathom.video/calls/${callId}` };
    let transcriptMethod = prior?.transcript_method ?? null;
    let audioMethod = prior?.audio_method ?? null;
    if (needTranscript) {
      try {
        const r = await ctx.request.get(`https://fathom.video/calls/${callId}/copy_transcript`, { headers, timeout: 90_000 });
        if (!r.ok()) throw new Error(`HTTP ${r.status()}`);
        const text = (await r.json()).plain_text;
        if (!text || text.length < 50) throw new Error('empty transcript');
        if (!text.slice(0, 600).includes(`/calls/${callId}`)) throw new Error('transcript header does not match this call');
        fs.writeFileSync(transcriptPath, text);
        transcriptMethod = 'api';
        console.log(`text  ${path.basename(dir)} (api, ${text.length} chars)`);
      } catch (e) { errors.push(`transcript(api): ${e.message.split('\n')[0]}`); }
    }
    if (needAudio) {
      console.log(`down  ${path.basename(dir)} (stream)`);
      try {
        await streamAudio(ctx, callId, audioPath);
        audioMethod = 'stream';
      } catch (e) {
        fs.rmSync(audioPath, { force: true });
        errors.push(`audio(stream): ${e.message.split('\n')[0]}`);
      }
    }
    const meta = { ...base, audio_method: audioMethod, transcript_method: transcriptMethod, call_id: callId,
      call_url: `https://fathom.video/calls/${callId}`,
      files: { audio: fs.existsSync(audioPath) ? 'audio.mp3' : null, transcript: fs.existsSync(transcriptPath) ? 'transcript.txt' : null },
      errors, synced_at: new Date().toISOString() };
    fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta, null, 2) + '\n');
    if (errors.length === 0) { console.log(`done  ${path.basename(dir)}`); return true; }
  } catch (e) {
    errors.push(`api: ${e.message.split('\n')[0]}`);
  }
  console.log(`retry ${path.basename(dir)} via browser  (${errors.join('; ')})`);
  return processMeetingBrowser(ctx, m);
}

function rebuildIndex() {
  fs.mkdirSync(MEET_DIR, { recursive: true });
  for (const n of fs.readdirSync(MEET_DIR)) { // drop folders that never received any file
    const d = path.join(MEET_DIR, n);
    if (fs.statSync(d).isDirectory() && fs.readdirSync(d).length === 0) fs.rmdirSync(d);
  }
  const rows = fs.readdirSync(MEET_DIR)
    .map((name) => ({ folder: name, meta: readMeta(path.join(MEET_DIR, name)) }))
    .filter((r) => r.meta)
    .sort((a, b) => (a.meta.date + a.folder).localeCompare(b.meta.date + b.folder));
  fs.writeFileSync(path.join(MEET_DIR, 'index.json'), JSON.stringify(rows.map((r) => ({ folder: r.folder, ...r.meta })), null, 2) + '\n');
  const line = (r) => {
    const m = r.meta;
    const link = m.call_url ? `[call](${m.call_url})` : '';
    const f = (k, label) => (m.files?.[k] ? `[${label}](<${encodeURI(r.folder).replace(/%20/g, ' ')}/${m.files[k]}>)` : '—');
    const a = m.no_access ? 'no access' : f('audio', 'audio');
    const t = m.no_access ? 'no access' : f('transcript', 'transcript');
    return `| ${m.date} | ${m.title.replace(/\|/g, '/')} | ${m.duration_mins ?? ''} | ${a} | ${t} | ${link} |`;
  };
  const md = [
    '# Fathom meetings',
    '',
    `${rows.length} meetings · generated ${new Date().toISOString().slice(0, 10)} · one folder per meeting: \`audio.mp3\`, \`transcript.txt\`, \`meta.json\``,
    '',
    '| Date | Meeting | Mins | Audio | Transcript | Fathom |',
    '|---|---|---|---|---|---|',
    ...rows.map(line),
    '',
  ].join('\n');
  fs.writeFileSync(path.join(MEET_DIR, 'INDEX.md'), md);
  console.log(`index ${rows.length} meetings -> ${path.join(MEET_DIR, 'INDEX.md')}`);
}

async function main() {
  const args = process.argv.slice(2);
  if (args.includes('--index')) return rebuildIndex();
  const show = args.includes('--show');
  const val = (flag) => { const i = args.indexOf(flag); return i === -1 ? null : args[i + 1]; };
  const limit = val('--limit') ? Number(val('--limit')) : Infinity;
  const only = val('--only');
  const manifestPath = args.find((a) => a.endsWith('.json'));
  if (!manifestPath) { console.error('Usage: node sync.mjs <manifest.json> [--show] [--limit N] [--only text] | --index'); process.exit(1); }
  if (!fs.existsSync(SESSION_FILE)) { console.error('Not signed in. Run: node fathom-audio.mjs login'); process.exit(1); }

  let jobs = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  jobs = jobs.map((j) => ({ ...j, share_token: j.share_token ?? j.share_url?.match(/\/share\/([^/?#]+)/)?.[1] ?? null, call_id: j.call_id ?? j.call_url?.match(/\/calls\/(\d+)/)?.[1] ?? null }));
  if (only) jobs = jobs.filter((j) => `${j.date} ${j.title}`.toLowerCase().includes(only.toLowerCase()));
  jobs = jobs.slice(0, limit);

  const ctx = await openBrowser(!show);
  await ctx.addCookies(JSON.parse(fs.readFileSync(SESSION_FILE, 'utf8')).cookies);
  let failed = 0;
  try {
    for (const job of jobs) job.dir = folderFor(job); // assign folders in order, before any parallel work
    let next = 0;
    const worker = async (w) => {
      for (;;) {
        const i = next++;
        if (i >= jobs.length) return;
        const job = jobs[i];
        console.log(`\n[${i + 1}/${jobs.length}] (w${w}) ${job.date} ${job.title}`);
        try { if (!(await processMeeting(ctx, job))) failed++; }
        catch (err) { failed++; console.error(`fail  ${job.title}: ${err.message}`); }
      }
    };
    await Promise.all(Array.from({ length: Math.min(WORKERS, jobs.length) }, (_, w) => worker(w + 1)));
  } finally {
    await ctx.close();
    rebuildIndex();
  }
  console.log(`\nfinished: ${jobs.length - failed} ok, ${failed} with problems`);
  process.exit(failed ? 1 : 0);
}

main();
