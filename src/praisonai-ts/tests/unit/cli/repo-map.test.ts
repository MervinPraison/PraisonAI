import { mkdir, mkdtemp, rm, writeFile } from 'fs/promises';
import { tmpdir } from 'os';
import { basename, dirname, join } from 'path';

import { createRepoMap, getRepoTree } from '../../../src/cli/features/repo-map';

describe('the tree of a repo map', () => {
    let root: string;

    const write = async (path: string, content = '') => {
        await mkdir(dirname(join(root, path)), { recursive: true });
        await writeFile(join(root, path), content);
    };
    /** The tree without the three lines above it */
    const treeOf = (summary: string) => summary.split('\n').slice(3);

    beforeEach(async () => {
        root = await mkdtemp(join(tmpdir(), 'repo-map-'));
    });
    afterEach(() => rm(root, { recursive: true, force: true }));

    it('shows each file once, below its directory', async () => {
        for (const path of ['src/agent/loop/run.ts', 'src/agent/simple.ts', 'src/index.ts', 'tests/a.test.ts', 'package.json']) {
            await write(path);
        }
        expect(treeOf(await getRepoTree(root))).toEqual([
            `${basename(root)}/`,
            '├── src/',
            '│   ├── agent/',
            '│   │   ├── loop/',
            '│   │   │   └── run.ts',
            '│   │   └── simple.ts',
            '│   └── index.ts',
            '├── tests/',
            '│   └── a.test.ts',
            '└── package.json',
        ]);
    });

    it('does not grow with the depth of the directories', async () => {
        await write('a/b/c/d/e/f/g/h/deep.ts');
        expect(treeOf(await getRepoTree(root))).toHaveLength(10);
    });

    it('stops at the depth that was asked for', async () => {
        await write('a/b/deep.ts');
        expect(treeOf(await getRepoTree(root, 1))).toEqual([`${basename(root)}/`, '└── a/']);
    });

    it('shows the number of symbols behind a file in a directory', async () => {
        await write('src/math.ts', 'export function add() {}\nexport class Sum {}\n');
        await write('src/empty.ts');
        const { summary } = await createRepoMap({ rootPath: root }).generate();
        expect(treeOf(summary)).toEqual([
            `${basename(root)}/`,
            '└── src/',
            '    ├── empty.ts',
            '    └── math.ts (2 symbols)',
        ]);
    });
});
