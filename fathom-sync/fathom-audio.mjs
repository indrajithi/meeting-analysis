#!/usr/bin/env node
// Downloads a Fathom meeting video through the web app's own "Download Video"
// menu item, converts it to MP3 audio, and deletes the video.
//
// Usage:
//   node fathom-audio.mjs login                  one-time sign-in (opens a visible browser)
//   node fathom-audio.mjs <call-url> [...]       headless download -> audio -> delete video
//
// Call URLs look like https://fathom.video/calls/123456789

import { chromium } from 'playwright';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PROFILE_DIR = path.join(os.homedir(), '.fathom-sync', 'profile');
// Fathom's login cookie is session-scoped, so the profile alone forgets it when
// the browser closes; the cookies are saved here and restored on every run.
const SESSION_FILE = path.join(os.homedir(), '.fathom-sync', 'session.json');
const AUDIO_DIR = path.resolve(import.meta.dirname, '..', 'audio');
const MONTHS = { Jan: 1, Feb: 2, Mar: 3, Apr: 4, May: 5, Jun: 6, Jul: 7, Aug: 8, Sep: 9, Oct: 10, Nov: 11, Dec: 12 };

// Real Chrome with a persistent profile: Google sign-in rejects bundled test
// browsers, and the profile keeps the Fathom session between runs.
function openBrowser(headless) {
  fs.mkdirSync(PROFILE_DIR, { recursive: true });
  return chromium.launchPersistentContext(PROFILE_DIR, {
    channel: 'chrome',
    headless,
    acceptDownloads: true,
    viewport: { width: 1400, height: 900 },
  });
}

// "[Internal] Team Debrief - Dec 10 2026.mp4" -> "2026-12-10 Internal Team Debrief"
function audioBaseName(suggested) {
  const stem = suggested.replace(/\.[^.]+$/, '');
  const m = stem.match(/^(.*) - ([A-Z][a-z]{2}) (\d{1,2}) (\d{4})$/);
  const clean = (s) => s.replace(/[\[\]]/g, '').replace(/[\/:*?"<>|]/g, '-').replace(/\s+/g, ' ').trim();
  if (!m) return clean(stem);
  const [, title, mon, day, year] = m;
  const date = `${year}-${String(MONTHS[mon]).padStart(2, '0')}-${day.padStart(2, '0')}`;
  return `${date} ${clean(title)}`;
}

async function login() {
  const ctx = await openBrowser(false);
  const page = ctx.pages()[0] ?? (await ctx.newPage());
  await page.goto('https://fathom.video/home');
  console.log('Sign in to Fathom in the opened window. This waits until you reach the Fathom home page...');
  // Fathom may land on any page after sign-in (home, a call, onboarding), and
  // Google sign-in may run in a popup, so poll every tab until one shows a
  // signed-in Fathom page.
  const deadline = Date.now() + 10 * 60_000;
  let lastUrls = '';
  for (;;) {
    const urls = ctx.pages().map((p) => p.url());
    if (urls.join(' ') !== lastUrls) console.log('  at:', (lastUrls = urls.join(' ')));
    const signedIn = urls.some((u) => /^https:\/\/fathom\.video\//.test(u) && !/sign_in|sign_up|\/users\/|\/auth/.test(u));
    if (signedIn) break;
    if (Date.now() > deadline) throw new Error('Timed out waiting for sign-in');
    await new Promise((r) => setTimeout(r, 2000));
  }
  await new Promise((r) => setTimeout(r, 3000)); // let the session cookie settle
  await ctx.storageState({ path: SESSION_FILE });
  fs.chmodSync(SESSION_FILE, 0o600);
  console.log('Signed in. Session saved to', SESSION_FILE);
  await ctx.close();
}

// audioTarget: explicit output path (manifest mode); otherwise the name is
// derived from the video's filename and saved under AUDIO_DIR.
async function processCall(ctx, url, audioTarget) {
  if (audioTarget && fs.existsSync(audioTarget)) {
    console.log(`skip  ${audioTarget} (audio already exists)`);
    return;
  }
  const page = await ctx.newPage();
  const target = new URL(url);
  target.searchParams.set('forceWeb', 'true'); // skip the "open in desktop app" redirect
  console.log(`open  ${target}`);
  await page.goto(target.toString(), { waitUntil: 'domcontentloaded' });

  if (/sign_in/.test(page.url())) throw new Error('Not signed in. Run: node fathom-audio.mjs login');

  // The options button sits next to Share; its menu opens on hover, not click.
  const menuButton = page.locator('page-call-detail-share-menu + button');
  await menuButton.waitFor({ timeout: 60_000 });
  console.log('hover ⋮ menu next to Share');
  await menuButton.hover();
  const downloadItem = page.getByText('Download Video', { exact: true });
  await downloadItem.waitFor({ timeout: 10_000 });
  console.log('click Download Video');

  const [download] = await Promise.all([
    page.waitForEvent('download', { timeout: 120_000 }),
    downloadItem.click(),
  ]);

  const audioPath = audioTarget ?? path.join(AUDIO_DIR, `${audioBaseName(download.suggestedFilename())}.mp3`);
  const base = path.basename(audioPath, '.mp3');
  fs.mkdirSync(path.dirname(audioPath), { recursive: true });
  if (fs.existsSync(audioPath)) {
    await download.cancel();
    console.log(`skip  ${base} (audio already exists)`);
    await page.close();
    return;
  }

  const videoPath = path.join(os.tmpdir(), `fathom-${Date.now()}-${download.suggestedFilename()}`);
  console.log(`down  ${download.suggestedFilename()}`);
  await download.saveAs(videoPath);
  await page.close();

  try {
    console.log(`audio ${audioPath}`);
    // Mono 64 kbps is plenty for speech and keeps an hour of audio near 30 MB.
    execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-i', videoPath,
      '-vn', '-ac', '1', '-c:a', 'libmp3lame', '-b:a', '64k', audioPath], { stdio: 'inherit' });
  } finally {
    fs.rmSync(videoPath, { force: true });
  }
  console.log(`done  ${base}`);
}

async function main() {
  let args = process.argv.slice(2);
  if (args[0] === 'login') return login();
  const show = args.includes('--show'); // run in a visible window to watch each step
  args = args.filter((a) => a !== '--show');

  // --manifest jobs.json: [{ "call_url": "...", "audio_path": "/abs/path.mp3" }, ...]
  let jobs;
  const mi = args.indexOf('--manifest');
  if (mi !== -1) {
    jobs = JSON.parse(fs.readFileSync(args[mi + 1], 'utf8')).map((j) => ({ url: j.call_url, audio: j.audio_path }));
  } else {
    jobs = args.map((url) => ({ url }));
    fs.mkdirSync(AUDIO_DIR, { recursive: true });
  }
  if (jobs.length === 0) {
    console.error('Usage: node fathom-audio.mjs login | [--show] <call-url> [...] | [--show] --manifest jobs.json');
    process.exit(1);
  }

  if (!fs.existsSync(SESSION_FILE)) {
    console.error('Not signed in. Run: node fathom-audio.mjs login');
    process.exit(1);
  }
  const ctx = await openBrowser(!show);
  await ctx.addCookies(JSON.parse(fs.readFileSync(SESSION_FILE, 'utf8')).cookies);
  let failed = 0;
  try {
    for (const [i, job] of jobs.entries()) {
      console.log(`\n[${i + 1}/${jobs.length}]`);
      try {
        await processCall(ctx, job.url, job.audio);
      } catch (err) {
        failed++;
        console.error(`fail  ${job.url}: ${err.message}`);
      }
    }
    console.log(`\nfinished: ${jobs.length - failed} ok, ${failed} failed`);
  } finally {
    await ctx.close();
  }
  process.exit(failed ? 1 : 0);
}

main();
