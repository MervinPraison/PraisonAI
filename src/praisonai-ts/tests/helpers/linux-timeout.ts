import { writeFileSync } from 'fs';
import { join } from 'path';

/**
 * Puts a `timeout -k <seconds> <seconds> command...` in `folder`. A sandbox is a
 * Linux computer and has one; the computer that plays the sandbox in a test may
 * not: macOS has none, but it has Perl.
 */
export function writeTimeoutCommand(folder: string): void {
  writeFileSync(join(folder, 'timeout'), `#!/usr/bin/perl
use Time::HiRes 'alarm';
my (undef, undef, $seconds, @command) = @ARGV;
my $late = 0;
my $child = fork();
if (!$child) { exec @command or exit 127; }
$SIG{ALRM} = sub { $late = 1; kill 'KILL', $child; };
alarm($seconds);
waitpid($child, 0);
exit($late ? 124 : $? >> 8);
`, { mode: 0o755 });
}
