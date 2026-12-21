import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Loop } from '../../../src/workflows/loop';

it('keeps quoted CSV records intact and preserves unquoted path separators', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'praison-loop-csv-'));
    try {
        const file = join(directory, 'input.csv');
        await writeFile(file, '  \r\nlabel,path\r\n"first ""row""\ncontinued",C:\\notes\\one\r\n  \r\nsecond,C:\\notes\\two\r\n');
        const loop = new Loop((item: { label: string; path: string }) => item.label + '|' + item.path, { fromCsv: file });
        expect((await loop.run({})).results).toEqual([
            'first "row"\ncontinued|C:\\notes\\one',
            'second|C:\\notes\\two',
        ]);
    } finally {
        await rm(directory, { recursive: true, force: true });
    }
});
