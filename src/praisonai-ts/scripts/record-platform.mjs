/**
 * Records what a chat platform really sends to a bot, for tests/fixtures/platforms.
 * It stands between the platform and your own test bot and passes everything on:
 *
 *   node scripts/record-platform.mjs <telegram|slack|discord|whatsapp> <port> [--out DIR] [--bot URL] [--platform-url URL]
 *
 *   Telegram, Slack, Discord   start the bot with `apiUrl: 'http://127.0.0.1:<port>'`
 *   Webhooks (WhatsApp too)    point the platform, by way of your tunnel, to /webhook on this port;
 *                              --bot is where the bot listens (http://127.0.0.1:8080/webhook)
 *   --platform-url             another address of the platform's API, such as your own Bot API server
 *
 * Each payload becomes one file in --out (./recorded-<platform>). In it, every word and number that a person
 * or the platform made up is replaced: tokens, phone numbers, names, ids, and the text of messages. The same
 * word is replaced in the same way everywhere, so a mention still names its user, and the places in `entities` are
 * moved with the text. What is kept are the names of fields, small numbers, symbols, the values listed in KEEP, and
 * a command of the bot at the start of a `text`. Look at a file before you share it.
 *
 * For a person with a real test bot. Not part of CI. It needs the `ws` package for Slack and Discord.
 */
import { randomInt } from 'node:crypto';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const API = {
  telegram: 'https://api.telegram.org', slack: 'https://slack.com/api', discord: 'https://discord.com/api/v10', whatsapp: undefined,
};

// ---- Replacing ------------------------------------------------------------

const oneOf = (words) => new RegExp(`^(?:${words.trim().split(/\s+/).join('|')})$`);
const MIME = oneOf(`
  image/(?:jpeg|png|gif|webp|heic) audio/(?:aac|amr|mp4|mpeg|ogg|opus|wav)(?:;.codecs=opus)? video/(?:mp4|3gpp|quicktime|webm)
  text/(?:plain|csv|html|markdown|vcard)(?:;.charset=utf-8)? application/(?:json|msword|octet-stream|pdf|zip|vnd[.](?:ms-|openxmlformats-)[a-z.-]+)
`);
const LANGUAGE = /^[a-z]{2}(?:[-_][A-Z]{2})?$/;
/**
 * The values of the platforms that are kept, by field. The same fields can hold a word of a person, such as "Mum" as
 * the `type` of a phone number, so a value that is not here is replaced. Add it when a platform has a new one.
 */
const KEEP = {
  t: oneOf(`
    READY RESUMED INTERACTION_CREATE TYPING_START PRESENCE_UPDATE USER_UPDATE VOICE_STATE_UPDATE WEBHOOKS_UPDATE
    MESSAGE_(?:CREATE|UPDATE|DELETE|DELETE_BULK|REACTION_ADD|REACTION_REMOVE|REACTION_REMOVE_ALL|REACTION_REMOVE_EMOJI|POLL_VOTE_ADD|POLL_VOTE_REMOVE)
    (?:CHANNEL|GUILD|THREAD|INTEGRATION|STAGE_INSTANCE|GUILD_ROLE|GUILD_MEMBER)_(?:CREATE|UPDATE|DELETE|ADD|REMOVE)
    CHANNEL_PINS_UPDATE THREAD_LIST_SYNC THREAD_MEMBERS?_UPDATE GUILD_(?:EMOJIS|STICKERS|INTEGRATIONS)_UPDATE GUILD_BAN_(?:ADD|REMOVE)
  `),
  type: oneOf(`
    private group supergroup channel mention hashtag cashtag bot_command url email phone_number bold italic underline strikethrough
    spoiler blockquote expandable_blockquote code pre text_link text_mention custom_emoji
    hello disconnect events_api event_callback url_verification slash_commands interactive block_actions block_suggestion view_submission
    view_closed shortcut message_action message app_mention app_home_opened reaction_added reaction_removed file_shared team_join
    member_(?:joined|left)_channel channel_(?:created|renamed?|deleted|archive|unarchive) pin_(?:added|removed) im_created
    rich_text(?:_(?:section|list|quote|preformatted))? section header context divider actions input mrkdwn plain_text (?:static|users|channels)_select
    link user usergroup broadcast emoji color date modal home
    text image audio voice video document sticker location contacts button button_reply list_reply nfm_reply order system
    reaction unsupported unknown edit revoke request_welcome user_changed_number user_changed_user_id individual
    rich gifv article poll_result role member regular free_customer_service free_entry_point
    business_initiated user_initiated referral_conversion marketing utility authentication service
  `),
  subtype: oneOf(`
    (?:bot|me)_message message_(?:changed|deleted|replied) thread_broadcast reply_broadcast file_(?:share|comment|mention) (?:un)?pinned_item
    (?:channel|group)_(?:join|leave|topic|purpose|name|archive|unarchive|posting_permissions) bot_(?:add|remove) assistant_app_thread reminder_add
  `),
  object: oneOf('whatsapp_business_account'),
  field: oneOf(`
    messages message_echoes smb_message_echoes smb_app_state_sync history calls user_preferences security flows business_capability_update
    account_(?:update|alerts|review_update|settings_update) phone_number_(?:quality|name)_update template_category_update
    message_template_(?:status|quality|components)_update
  `),
  status: oneOf(`
    sent delivered read played failed deleted warning accepted online idle dnd offline invisible
    creator administrator member restricted left kicked
  `),
  messaging_product: oneOf('whatsapp'),
  channel_type: oneOf('im mpim channel group app_home'),
  mime_type: MIME,
  mimetype: MIME,
  content_type: MIME,
  filetype: oneOf('text markdown csv json html pdf zip docx? xlsx? pptx? jpe?g png gif webp heic mp3 mp4 m4a mov ogg wav webm'),
  language_code: LANGUAGE,
  locale: LANGUAGE,
  guild_locale: LANGUAGE,
  source_type: oneOf('ad post'),
  media_type: oneOf('image video'),
  category: oneOf('marketing marketing_lite utility authentication authentication-international service referral_conversion'),
  pricing_model: oneOf('CBP PMP'),
  session_type: oneOf('normal'),
};
const keeps = (field, value) => Object.hasOwn(KEEP, field) && KEEP[field].test(value);
/** The commands that every bot of the SDK has. A command with another name can be a word of a person. */
const COMMAND = /^\/(?:help|status|new|stop|whoami|approve|deny)(?=\s|@|$)/;
const TIME_FIELD = /^(?:date|time|timestamp|.*_(?:date|time|timestamp))$/;
const ISO_TIME = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d/;
const ID_FIELD = /(?:^|_)id$/;
const PHONE_FIELD = /^(?:from|to|input|wa_id|recipient_id|phone|.*phone_number)$/;
/** An id of Slack. Its first letter says what it is: U a user, C a channel. */
const SLACK_ID = /^[A-Z](?=[A-Z]*\d)[A-Z0-9]{7,}$/;
/** The name of a field, and not an id that is used as one: `resolved.users` of Discord, the profile fields of Slack. */
const isFieldName = (key) => /^(?:\d{1,4}|[a-z_][\w-]*)$/i.test(key) && !/^[A-Z][A-Z0-9]{7,}$/.test(key);
const WORD = String.raw`(?:(?!\p{Variation_Selector})[\p{Alphabetic}\p{M}\p{N}])+`;
/** Parts of a text that carry no secret and give it its form, then an address, then a word. */
const PARTS = new RegExp(String.raw`&(?:amp|lt|gt);|<!(?:here|channel|everyone)>|\bwamid\b|\b((?:https?|wss?):\/\/)([^\s|<>")\]]+)|${WORD}`, 'gu');

/** A function that replaces everything personal in a payload, and remembers what it put in place of what. */
export function createScrubber() {
  const words = new Map();
  const used = new Set();
  const pick = (letters) => letters[randomInt(letters.length)];

  const random = (word) => [...word].map((char) => {
    if (/[0-9]/.test(char)) return pick('0123456789');
    if (/\p{N}/u.test(char)) return '1'.repeat(char.length);
    return Array.from(char, () => pick('abcdefghijklmnopqrstuvwxyz')).join('').padEnd(char.length, 'x');
  }).join('');
  /** The same length and kind; the first digit stays other than 0, so that a number keeps its length. */
  const replacement = (word, phone) => {
    // 555-01xx is reserved for made-up numbers. Only a number in one piece gets here, with 11 to 15 digits or in a field
    // for phone numbers. One with spaces, or with 10 digits in a text, becomes random digits: they can be a real number.
    if (phone) return `1${randomInt(201, 990)}55501${String(randomInt(100)).padStart(2, '0')}`;
    const made = random(word);
    return made.startsWith('0') && !word.startsWith('0') ? `1${made.slice(1)}` : made;
  };
  const replaceWord = (word, phone = false) => {
    const key = word.toLowerCase();
    if (!words.has(key)) {
      const kind = SLACK_ID.test(word) ? key[0] : '';
      const isPhone = /^\d+$/.test(word) && (word.length >= 11 ? word.length <= 15 : phone && word.length >= 7);
      let made;
      // Short words run out: then it gets longer.
      for (let tries = 0; !made || used.has(made) || made === key; tries++) {
        made = kind + replacement(key.slice(kind.length), isPhone) + random('0'.repeat(Math.max(0, tries - 50)));
      }
      used.add(made);
      words.set(key, made);
    }
    const made = words.get(key);
    if (word === key) return made;
    if (word === word.toUpperCase()) return made.toUpperCase();
    return [...made].map((char, i) => (/\p{Lu}/u.test(word[i] ?? '') ? char.toUpperCase() : char)).join('');
  };
  /** `moves` gets the place, the old length and the new length of each part. */
  const text = (value, field = '', moves = []) => {
    const command = field === 'text' ? COMMAND.exec(value)?.[0] ?? '' : '';
    return command + value.slice(command.length).replace(PARTS, (part, scheme, rest, at) => {
      let made = part;
      if (scheme) made = `${scheme}example.com/${rest.replace(/^[^/]*\/?/, '').replace(new RegExp(WORD, 'gu'), (word) => replaceWord(word))}`;
      else if (!/^[&<]/.test(part) && part !== 'wamid') made = replaceWord(part, PHONE_FIELD.test(field));
      moves.push([command.length + at, part.length, made.length]);
      return made;
    });
  };
  /** Telegram says where in a text a mention or a link is: `entities` of `text`, `caption_entities` of `caption`. */
  const moveEntities = (entities, value, field) => {
    const moves = [];
    text(value, field, moves);
    const moved = (place) => {
      let by = 0;
      for (const [at, before, after] of moves) {
        if (place <= at) break;
        if (place < at + before) return at + by + Math.min(place - at, after);
        by += after - before;
      }
      return place + by;
    };
    return entities.map((entity) => {
      const { offset, length } = entity ?? {};
      if (!Number.isInteger(offset) || !Number.isInteger(length)) return entity;
      return { ...entity, offset: moved(offset), length: moved(offset + length) - moved(offset) };
    });
  };
  const number = (value) => {
    // The ids of Telegram's groups and channels are a number behind -100.
    const [, before = '', rest] = /^(100(?=\d{10}$))?(\d+)$/.exec(String(Math.abs(value)));
    return Math.sign(value) * Number(before + replaceWord(rest));
  };

  return function scrub(value, field = '') {
    if (Array.isArray(value)) return value.map((item) => scrub(item, field));
    if (value && typeof value === 'object') {
      return Object.fromEntries(Object.entries(value).map(([key, item]) => {
        const about = /^(?:(\w+)_)?entities$/.exec(key);
        const where = about?.[1] ?? 'text';
        const moved = about && Array.isArray(item) && typeof value[where] === 'string' ? moveEntities(item, value[where], where) : item;
        return [isFieldName(key) ? key : text(key), scrub(moved, key)];
      }));
    }
    if (typeof value === 'string') {
      if (keeps(field, value)) return value;
      if (ISO_TIME.test(value)) return '2026-01-01T00:00:00.000000+00:00';
      if (TIME_FIELD.test(field) && /^\d{10}$/.test(value)) return '1767225600';
      return text(value, field);
    }
    if (typeof value !== 'number') return value;
    if (TIME_FIELD.test(field) && value > 1e9) return 1767225600;
    if (!Number.isInteger(value) || /^l(?:at|ong)itude$/.test(field)) return 0; // A place on the map is personal.
    if (field === 'code' || !value) return value; // Error codes have six digits.
    return ID_FIELD.test(field) || Math.abs(value) >= 100_000 ? number(value) : value;
  };
}

// ---- Passing on -----------------------------------------------------------

async function read(stream) {
  const parts = [];
  for await (const part of stream) parts.push(part);
  return Buffer.concat(parts);
}

const parse = (body) => {
  try {
    return JSON.parse(String(body));
  } catch {
    return undefined;
  }
};

/** Whether a request was made to this machine. Through a tunnel it was made to the address of the tunnel. */
const isLocal = ({ headers: { host = '' } }) => /^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i.test(host);

/** What to call the file of a payload. */
const nameOf = (payload) => String(
  payload.t ?? payload.payload?.event?.type ?? payload.event?.type ?? payload.entry?.[0]?.changes?.[0]?.value?.messages?.[0]?.type
  ?? (payload.entry?.[0]?.changes?.[0]?.value?.statuses ? 'status' : undefined) ?? payload.type
  ?? (payload.update_id === undefined ? undefined : Object.keys(payload).find((key) => key !== 'update_id'))
  ?? (payload.op === undefined ? 'payload' : `op-${payload.op}`),
).replace(/[^\w-]/g, '') || 'payload';

/** Start recording. */
export async function startRecorder({
  platform, port, out = `recorded-${platform}`, bot = 'http://127.0.0.1:8080/webhook', platformUrl = API[platform], log = console.log,
}) {
  if (!Object.keys(API).includes(platform)) throw new Error(`The platform must be one of: ${Object.keys(API).join(', ')}.`);
  const folder = resolve(out);
  mkdirSync(folder, { recursive: true });
  const scrub = createScrubber();
  /** Real addresses of the platform's sockets; the bot gets one of ours for each. */
  const sockets = [];
  const open = new Set();
  let count = Math.max(0, ...readdirSync(folder).map((name) => parseInt(name, 10) || 0));
  let own;

  const record = (payload) => {
    if (!payload || typeof payload !== 'object') return;
    const file = join(folder, `${String(++count).padStart(3, '0')}-${nameOf(payload)}.json`);
    try {
      writeFileSync(file, `${JSON.stringify(scrub(payload), null, 2)}\n`, { flag: 'wx' });
      log(`recorded ${file}`);
    } catch (error) {
      log(`could not write ${file}: ${error.code ?? error.name}`); // The bot goes on.
    }
  };
  const socketFor = (url) => `${own.replace('http', 'ws')}/socket/${sockets.push(url) - 1}`;

  const forward = async (url, req, body) => {
    const { host, connection, 'content-length': _length, 'accept-encoding': _encoding, 'transfer-encoding': _transfer, ...headers } = req.headers;
    const response = await fetch(url, { method: req.method, headers, body: body.length ? body : undefined, redirect: 'manual' });
    const answer = { status: response.status, headers: {}, body: Buffer.from(await response.arrayBuffer()) };
    for (const [name, value] of response.headers) {
      if (/^(content-type|retry-after|x-ratelimit-)/.test(name)) answer.headers[name] = value;
    }
    return answer;
  };

  const server = http.createServer(async (req, res) => {
    try {
      const body = await read(req);
      const { pathname, search } = new URL(req.url, 'http://localhost');
      let answer;
      if (pathname === '/webhook') {
        const sent = parse(body);
        // The bytes stay as they are: the platform signed them.
        answer = await forward(`${bot}${search}`, req, body);
        // What the bot refuses is not from the platform.
        if (answer.status !== 401) record(sent);
      } else if (!isLocal(req)) {
        // A tunnel is for the webhook. It must not lead anybody else to the platform.
        answer = { status: 403, headers: {}, body: Buffer.from('only /webhook is open to other machines') };
      } else if (platformUrl) {
        answer = await forward(platformUrl.replace(/\/+$/, '') + pathname + search, req, body);
        const json = parse(answer.body);
        if (platform === 'telegram' && pathname.endsWith('/getUpdates')) for (const update of json?.result ?? []) record(update);
        if ((pathname === '/apps.connections.open' || pathname.startsWith('/gateway')) && json?.url) {
          answer.body = Buffer.from(JSON.stringify({ ...json, url: socketFor(json.url) }));
        }
      } else {
        answer = { status: 404, headers: {}, body: Buffer.from('not found') };
      }
      res.writeHead(answer.status, answer.headers);
      res.end(answer.body);
    } catch (error) {
      // The address can hold the bot's token, so it is not in the message.
      log(`could not pass on a request: ${error.cause?.code ?? error.name}`);
      if (!res.headersSent) res.writeHead(502);
      res.end();
    }
  });

  if (platform === 'slack' || platform === 'discord') {
    const { WebSocket, WebSocketServer } = await import('ws').catch(() => {
      throw new Error('Recording Slack or Discord needs the ws package: npm install --no-save ws');
    });
    const accept = new WebSocketServer({ server });
    accept.on('connection', (toBot, req) => {
      const { pathname, search } = new URL(req.url, 'http://localhost');
      const real = sockets[Number(/^\/socket\/(\d+)$/.exec(pathname)?.[1])];
      if (!real || !isLocal(req)) return toBot.close(1008);
      const address = new URL(real);
      if (search) address.search = search; // Discord's version and encoding, which the bot chooses.
      const toPlatform = new WebSocket(address);
      const waiting = [];
      open.add(toBot).add(toPlatform);
      toBot.on('message', (data) => (toPlatform.readyState === WebSocket.OPEN ? toPlatform.send(String(data)) : waiting.push(String(data))));
      toPlatform.on('open', () => waiting.splice(0).forEach((data) => toPlatform.send(data)));
      toPlatform.on('message', (data) => {
        const message = parse(data);
        // Heartbeats and their answers say nothing.
        if (platform !== 'discord' || ![1, 10, 11].includes(message?.op)) record(message);
        if (message?.d?.resume_gateway_url) message.d.resume_gateway_url = socketFor(message.d.resume_gateway_url);
        toBot.send(message ? JSON.stringify(message) : String(data));
      });
      const end = (one, other) => {
        one.on('error', () => other.terminate());
        // These codes mean "none was given" and cannot be sent.
        one.on('close', (code, reason) => {
          open.delete(one);
          if ([1005, 1006, 1015].includes(code)) other.terminate();
          else if (other.readyState === WebSocket.OPEN) other.close(code, reason);
          else other.terminate();
        });
      };
      end(toBot, toPlatform);
      end(toPlatform, toBot);
    });
  }

  await new Promise((done, failed) => server.once('error', failed).listen(port, '127.0.0.1', done));
  own = `http://127.0.0.1:${server.address().port}`;
  return {
    url: own,
    folder,
    close: () => new Promise((done) => {
      for (const socket of open) socket.terminate();
      server.close(() => done());
      server.closeAllConnections?.();
    }),
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { positionals: [platform, port], values } = parseArgs({ allowPositionals: true, options: { out: { type: 'string' }, bot: { type: 'string' }, 'platform-url': { type: 'string' } } });
  if (!Object.keys(API).includes(platform) || !/^\d+$/.test(port ?? '')) {
    console.error(`Usage: node scripts/record-platform.mjs <${Object.keys(API).join('|')}> <port> [--out DIR] [--bot URL] [--platform-url URL]`);
    process.exit(2);
  }
  const { url, folder } = await startRecorder({ platform, port: Number(port), out: values.out, bot: values.bot, platformUrl: values['platform-url'] });
  console.log(platform === 'whatsapp' ? `Point the webhook of WhatsApp to ${url}/webhook, by way of your tunnel.` : `Start your bot with apiUrl: '${url}'.`);
  console.log(`Payloads are written to ${folder}. Stop with Ctrl+C, and look at each file before you share it.`);
}
