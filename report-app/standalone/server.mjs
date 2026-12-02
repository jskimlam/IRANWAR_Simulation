import http from 'node:http';
import { Readable } from 'node:stream';
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { randomUUID, randomBytes, pbkdf2Sync } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import worker from '../dist/server/index.js';

const directory = process.env.DATA_DIR || '/data';
const origin = new URL(process.env.PUBLIC_ORIGIN).origin;
const password = process.env.REPORT_PASSWORD;
const contentKey = process.env.CONTENT_KEY;
if (!password || !contentKey || Buffer.from(contentKey, 'base64').length !== 32) {
  throw new Error('REPORT_PASSWORD and a 32-byte base64 CONTENT_KEY are required.');
}
mkdirSync(directory, { recursive: true, mode: 0o700 });
const db = new DatabaseSync(resolve(directory, 'reports.sqlite'));
db.exec('PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS objects (key TEXT PRIMARY KEY, body TEXT NOT NULL, etag TEXT NOT NULL)');
const read = db.prepare('SELECT body, etag FROM objects WHERE key = ?');
const create = db.prepare('INSERT OR IGNORE INTO objects VALUES (?, ?, ?)');
const replace = db.prepare('UPDATE objects SET body = ?, etag = ? WHERE key = ? AND etag = ?');
const upsert = db.prepare('INSERT INTO objects VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET body = excluded.body, etag = excluded.etag');
const remove = db.prepare('DELETE FROM objects WHERE key = ?');
const bucket = {
  get(key) {
    const row = read.get(key);
    return row && { etag: row.etag, json: async () => JSON.parse(row.body) };
  },
  put(key, body, { onlyIf } = {}) {
    const etag = randomUUID();
    let result;
    if (onlyIf?.etagMatches) result = replace.run(body, etag, key, onlyIf.etagMatches);
    else if (onlyIf?.etagDoesNotMatch === '*') result = create.run(key, body, etag);
    else result = upsert.run(key, body, etag);
    return result.changes ? { etag } : null;
  },
  delete(key) { remove.run(key); }
};
const salt = randomBytes(16).toString('hex');
const initialAuth = JSON.stringify({ salt, hash: pbkdf2Sync(password, salt, 100000, 32, 'sha256').toString('hex'), version: randomUUID() });
create.run('auth/current', initialAuth, randomUUID());
create.run('config/session', randomBytes(32).toString('hex'), randomUUID());
const env = { BUCKET: bucket, INITIAL_AUTH: initialAuth, CONTENT_KEY: contentKey, SESSION_SECRET: read.get('config/session').body };

http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, origin);
    if (url.origin !== origin) { res.writeHead(400).end(); return; }
    const headers = new Headers();
    for (const name of ['origin', 'cookie', 'content-type']) {
      if (req.headers[name]) headers.set(name, req.headers[name]);
    }
    const options = { method: req.method, headers };
    if (!['GET', 'HEAD'].includes(req.method)) {
      const chunks = [];
      let bytes = 0;
      for await (const chunk of req) {
        bytes += chunk.length;
        if (bytes > 2000000) { res.writeHead(413).end(); return; }
        chunks.push(chunk);
      }
      options.body = Buffer.concat(chunks);
    }
    const reply = await worker.fetch(new Request(url, options), env);
    res.writeHead(reply.status, Object.fromEntries(reply.headers));
    if (reply.body) Readable.fromWeb(reply.body).pipe(res);
    else res.end();
  } catch {
    if (!res.headersSent) res.writeHead(500);
    res.end();
  }
}).listen(Number(process.env.PORT || 3000), '0.0.0.0');
