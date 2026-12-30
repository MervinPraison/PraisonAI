/**
 * The people who write in one session of the gateway next to its owner, for
 * `sessionVisibility: 'shared'`. Only a gateway with that setting loads this file.
 *
 * Each has a seat with a name of its own, `member-2` and so on, by which the others
 * know who asked. A member whose connection broke off gets the same seat back with
 * its key. The name is told to everybody in the session, the key only to its member.
 *
 * Python parity: the observers with `SessionSharingRole.MEMBER` in
 * praisonai_bot/gateway/server.py.
 */
import { randomUUID } from '../utils/uuid';
import type { Operator } from './access';

/** Members of one session at the same time. */
export const MAX_MEMBERS = 50;
/** Seats that are remembered. Of those nobody sits on, the oldest are forgotten first. */
const KEPT_SEATS = 200;

export interface Seat<C> {
  key: string;
  readonly name: string;
  readonly principal?: string;
  client?: C;
}

export class Members<C extends { operator: Operator; seat?: Seat<C> }> {
  /** By key, the oldest first. */
  private readonly seats = new Map<string, Seat<C>>();
  /** The owner is the first. */
  private last = 1;

  /** The connected members. */
  clients(): C[] {
    return [...this.seats.values()].flatMap(({ client }) => client ?? []);
  }

  /** The seat for a client that joins, which is not on it yet. Undefined when all are taken. */
  seatFor(client: C, key: unknown): Seat<C> | undefined {
    const { principal } = client.operator;
    const own = [...this.seats.values()].filter((seat) => seat.principal === principal);
    const kept = own.find((seat) => seat.client === client || seat.key === key);
    if (kept?.client) return kept;
    if (this.clients().length >= MAX_MEMBERS) return undefined;
    if (kept) return kept;
    // A token of its own says who comes back. One token for all does not, so there it is somebody new.
    const free = principal === undefined ? undefined : own.find((seat) => !seat.client);
    const seat: Seat<C> = { key: randomUUID(), name: free?.name ?? `member-${++this.last}`, principal };
    if (free) this.seats.delete(free.key);
    this.seats.set(seat.key, seat);
    for (const [old, { client: taken }] of this.seats) {
      if (this.seats.size <= KEPT_SEATS) break;
      if (!taken && old !== seat.key) this.seats.delete(old);
    }
    return seat;
  }
}
