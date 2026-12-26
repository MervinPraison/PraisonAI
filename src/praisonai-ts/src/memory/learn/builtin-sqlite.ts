/**
 * Node's own SQLite behind the few `better-sqlite3` calls the learn store makes,
 * or `undefined` where Node has none (before 22.5).
 */
export function builtinSqlite(): (new (file: string) => unknown) | undefined {
  let DatabaseSync: any;
  try {
    // Synchronous, because the store's methods are.
    DatabaseSync = (process as { getBuiltinModule?: (name: string) => any }).getBuiltinModule?.('node:sqlite')?.DatabaseSync;
  } catch {
    // Node 22.5 to 22.12 has it only behind a flag.
  }
  if (!DatabaseSync) return undefined;
  return class extends DatabaseSync {
    constructor(file: string) {
      super(file);
      // Wait while another process writes, as better-sqlite3 does.
      this.pragma('busy_timeout = 5000');
    }
    pragma(source: string): void {
      this.exec(`PRAGMA ${source}`);
    }
  };
}
