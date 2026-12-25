/**
 * The body of an OTLP trace export: built once in the shape of OTLP's JSON
 * encoding, and written as protobuf from the field numbers below, because some
 * backends accept only protobuf.
 * https://github.com/open-telemetry/opentelemetry-proto/tree/main/opentelemetry/proto
 */

export type AttributeValue = string | number | boolean;

export interface OtlpKeyValue {
  key: string;
  value: { stringValue: string } | { boolValue: boolean } | { intValue: string } | { doubleValue: number };
}

export interface OtlpSpan {
  traceId: string;
  spanId: string;
  parentSpanId?: string;
  name: string;
  /** 1 internal, 2 server, 3 client, 4 producer, 5 consumer. */
  kind: number;
  /** Nanoseconds; text, because they are too large for a number. */
  startTimeUnixNano: string;
  endTimeUnixNano: string;
  attributes: OtlpKeyValue[];
  droppedAttributesCount: number;
  events: Array<{ timeUnixNano: string; name: string; attributes: OtlpKeyValue[]; droppedAttributesCount: number }>;
  droppedEventsCount: number;
  links: never[];
  droppedLinksCount: number;
  /** 0 unset, 1 ok, 2 error. */
  status: { code: number; message?: string };
}

export function keyValues(attributes: Record<string, unknown> = {}): OtlpKeyValue[] {
  const result: OtlpKeyValue[] = [];
  for (const [key, value] of Object.entries(attributes)) {
    if (value === undefined || value === null) continue;
    if (typeof value === 'boolean') result.push({ key, value: { boolValue: value } });
    else if (Number.isSafeInteger(value)) result.push({ key, value: { intValue: String(value) } });
    else if (typeof value === 'number') result.push({ key, value: Number.isFinite(value) ? { doubleValue: value } : { stringValue: String(value) } });
    else result.push({ key, value: { stringValue: typeof value === 'string' ? value : JSON.stringify(value) ?? String(value) } });
  }
  return result;
}

export function traceRequest(resource: Record<string, unknown>, scope: { name: string; version?: string }, spans: OtlpSpan[]) {
  return { resourceSpans: [{ resource: { attributes: keyValues(resource), droppedAttributesCount: 0 }, scopeSpans: [{ scope, spans }] }] };
}

// ---- protobuf ----

type Scalar = 'text' | 'hex' | 'varint' | 'bool' | 'fixed64' | 'double';
interface Schema { [field: string]: [number: number, type: Scalar | Schema] }

const ANY_VALUE: Schema = { stringValue: [1, 'text'], boolValue: [2, 'bool'], intValue: [3, 'varint'], doubleValue: [4, 'double'] };
const KEY_VALUE: Schema = { key: [1, 'text'], value: [2, ANY_VALUE] };
const EVENT: Schema = { timeUnixNano: [1, 'fixed64'], name: [2, 'text'], attributes: [3, KEY_VALUE] };
const SPAN: Schema = {
  traceId: [1, 'hex'], spanId: [2, 'hex'], parentSpanId: [4, 'hex'], name: [5, 'text'], kind: [6, 'varint'],
  startTimeUnixNano: [7, 'fixed64'], endTimeUnixNano: [8, 'fixed64'], attributes: [9, KEY_VALUE],
  events: [11, EVENT], status: [15, { message: [2, 'text'], code: [3, 'varint'] }],
};
const REQUEST: Schema = {
  resourceSpans: [1, {
    resource: [1, { attributes: [1, KEY_VALUE] }],
    scopeSpans: [2, { scope: [1, { name: [1, 'text'], version: [2, 'text'] }], spans: [2, SPAN] }],
  }],
};

const text = new TextEncoder();

function varint(value: number | string): Uint8Array {
  let rest = BigInt.asUintN(64, BigInt(value));
  const bytes: number[] = [];
  do {
    const low = Number(rest & 127n);
    rest >>= 7n;
    bytes.push(rest > 0n ? low | 128 : low);
  } while (rest > 0n);
  return Uint8Array.from(bytes);
}

function eightBytes(write: (view: DataView) => void): Uint8Array {
  const bytes = new Uint8Array(8);
  write(new DataView(bytes.buffer));
  return bytes;
}

/** The pieces of a message; joined once at the end, so nothing is copied again at each level. */
function message(value: Record<string, any>, schema: Schema, out: Uint8Array[]): number {
  let size = 0;
  const put = (bytes: Uint8Array) => { out.push(bytes); size += bytes.length; };
  for (const [field, [number, type]] of Object.entries(schema)) {
    for (const item of Array.isArray(value[field]) ? value[field] : [value[field]]) {
      if (item === undefined || item === null) continue;
      const tag = (wireType: number) => put(varint(number * 8 + wireType));
      if (type === 'varint' || type === 'bool') {
        tag(0);
        put(varint(type === 'bool' ? Number(item) : item));
      } else if (type === 'fixed64' || type === 'double') {
        tag(1);
        put(eightBytes((view) => (type === 'double' ? view.setFloat64(0, item, true) : view.setBigUint64(0, BigInt(item), true))));
      } else {
        tag(2);
        const inner: Uint8Array[] = [];
        let length: number;
        if (type === 'text' || type === 'hex') {
          inner.push(type === 'text' ? text.encode(item) : Uint8Array.from(item.match(/../g) ?? [], (pair: string) => parseInt(pair, 16)));
          length = inner[0].length;
        } else {
          length = message(item, type, inner);
        }
        put(varint(length));
        for (const bytes of inner) out.push(bytes);
        size += length;
      }
    }
  }
  return size;
}

export function encodeProtobuf(request: ReturnType<typeof traceRequest>): Uint8Array {
  const parts: Uint8Array[] = [];
  const body = new Uint8Array(message(request, REQUEST, parts));
  let offset = 0;
  for (const part of parts) {
    body.set(part, offset);
    offset += part.length;
  }
  return body;
}

/** How many spans the answer to an export says were refused, although its status was 200. */
export function rejectedSpans(body: Uint8Array, contentType: string): number {
  try {
    if (contentType.includes('json')) {
      return Number(JSON.parse(new TextDecoder().decode(body))?.partialSuccess?.rejectedSpans ?? 0) || 0;
    }
    if (!contentType.includes('protobuf')) return 0;
    // ExportTraceServiceResponse { partial_success = 1 { rejected_spans = 1, error_message = 2 } }
    let at = 0;
    const read = () => {
      let value = 0;
      for (let shift = 1; at < body.length; shift *= 128) {
        const byte = body[at++];
        value += (byte & 127) * shift;
        if (byte < 128) break;
      }
      return value;
    };
    if (read() !== 10 || read() === 0) return 0;
    return read() === 8 ? read() : 0;
  } catch {
    return 0;
  }
}
