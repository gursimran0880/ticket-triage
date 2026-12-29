/* Turns guide.html into docs/ticket-triage-guide.pdf with Chrome or Edge.
   Run "npm ci" in web/ first, because the guide uses the site's fonts:  node docs/guide/build.mjs */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const browser = [
  process.env.CHROME,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
].find((path) => path && existsSync(path));
if (!browser) throw new Error('Chrome or Edge not found. Set CHROME to its full path.');

const profile = mkdtempSync(join(tmpdir(), 'guide-'));
const run = (...args) =>
  execFileSync(browser, ['--headless=new', '--disable-gpu', `--user-data-dir=${profile}`, '--allow-file-access-from-files',
    '--virtual-time-budget=5000', ...args, pathToFileURL(join(here, 'guide.html')).href],
  { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 1e8, timeout: 60_000 });
try {
  const problems = /data-problems="([^"]*)"/.exec(run('--dump-dom'))?.[1].replaceAll('&quot;', '"');
  if (!problems) throw new Error('The guide did not finish drawing.');
  const list = JSON.parse(problems);
  if (list.length) {
    console.error(list.join('\n'));
    process.exitCode = 1;
  }
  const out = join(here, '..', 'ticket-triage-guide.pdf');
  run('--no-pdf-header-footer', '--generate-pdf-document-outline', `--print-to-pdf=${out}`);
  const pdf = readFileSync(out, 'latin1');
  const missing = ['Newsreader', 'Inter', 'DMMono', 'ReenieBeanie'].filter((font) => !pdf.includes(font));
  if (missing.length) throw new Error(`These fonts are missing from the PDF, so build it again: ${missing.join(', ')}`);
  console.log(`Wrote ${out}`);
} finally {
  rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 });
}
