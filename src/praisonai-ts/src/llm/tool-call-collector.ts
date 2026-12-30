import type { ToolCall } from './providers/types';

/** One piece of a tool call, as streamed by an OpenAI-compatible server. */
interface ToolCallPiece {
  index?: number | null;
  id?: string | null;
  function?: { name?: string | null; arguments?: string | object | null };
}

/** Arguments as the text that OpenAI's format asks for. Some servers send the object itself. */
export function argumentText(value: unknown): string {
  return typeof value === 'string' ? value : value === undefined || value === null ? '' : JSON.stringify(value);
}

/**
 * Joins streamed tool-call pieces. The protocol tells calls apart by `index`,
 * but some servers leave it out or send 0 for every call, so a new `id` with a
 * name also starts a new call. A new `id` alone does not: older vLLM releases
 * send another one with every piece. Others give all calls of an answer the
 * same `id`, so a name at a new `index` starts a new call there.
 */
export class ToolCallCollector {
  private calls: ToolCall[] = [];
  private byIndex = new Map<number, ToolCall>();
  private byId = new Map<string, ToolCall>();
  private active: ToolCall | undefined;
  private activeIndex: number | undefined;

  /** The call that `piece` belongs to, as it is now. */
  add(piece: ToolCallPiece): ToolCall {
    const index = piece.index ?? undefined;
    const indexed = index === undefined ? undefined : this.byIndex.get(index);
    const fallback = indexed ?? (index === undefined || this.activeIndex === undefined ? this.active : undefined);
    const known = piece.id ? this.byId.get(piece.id) : undefined;
    if (known && index !== undefined && indexed !== known && [...this.byIndex.values()].includes(known)) {
      if (indexed && indexed.id === piece.id) this.byId.set(piece.id!, indexed); // a later piece of that call
      else if (!indexed && piece.function?.name) this.byId.delete(piece.id!); // a new call with a used id
    }
    let call = piece.id ? this.byId.get(piece.id) : undefined;
    if (!call && fallback && (!piece.id || !fallback.id || !piece.function?.name)) {
      call = fallback;
    }
    if (!call) {
      call = { id: '', type: 'function', function: { name: '', arguments: '' } };
      this.calls.push(call);
    }
    if (call !== this.active) this.activeIndex = undefined;
    if (index !== undefined) {
      this.byIndex.set(index, call);
      this.activeIndex = index;
    }
    this.active = call;
    if (piece.id) {
      call.id ||= piece.id;
      this.byId.set(piece.id, call);
    }
    if (piece.function?.name) call.function.name = piece.function.name;
    const given = piece.function?.arguments;
    // An object is whole, so it takes the place of what is there.
    if (given) call.function.arguments = typeof given === 'string' ? call.function.arguments + given : argumentText(given);
    return call;
  }

  /** The calls so far, in protocol index order when every call has its own index. */
  list(): ToolCall[] {
    const { calls, byIndex } = this;
    return byIndex.size === calls.length && new Set(byIndex.values()).size === calls.length
      ? [...byIndex.entries()].sort(([a], [b]) => a - b).map(([, call]) => call)
      : [...calls];
  }
}
