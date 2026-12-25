import { startModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { createGraphRAG, GraphStore, type GraphRAG } from '../../../src/knowledge/graph-rag';
import { RAG } from '../../../src/rag';

async function languages(): Promise<GraphRAG> {
  const graph = createGraphRAG();
  await graph.addDocument({ id: 'ts', content: 'TypeScript is a typed superset' });
  await graph.addDocument({ id: 'js', content: 'A language for web pages' });
  await graph.addDocument({ id: 'tea', content: 'Tea is a drink' });
  graph.addRelationship('ts', 'js', 'extends');
  return graph;
}

describe('GraphRAG', () => {
  it('follows relations from the documents that match, and finds nothing for other questions', async () => {
    const graph = await languages();
    const found = await graph.query('What is TypeScript?');
    expect(found.nodes.map((node) => node.id)).toEqual(['ts', 'js']);
    expect(found.edges.map((edge) => edge.id)).toEqual(['ts-extends-js']);
    expect((await graph.query('Where is Paris?')).nodes).toEqual([]);
  });

  it('keeps every good match when one has many neighbors, and names each edge once', async () => {
    const graph = createGraphRAG();
    for (let i = 0; i < 8; i++) await graph.addDocument({ id: `n${i}`, content: `neighbor ${i}` });
    await graph.addDocument({ id: 'a', content: 'red apple apple' });
    await graph.addDocument({ id: 'b', content: 'green apple' });
    for (let i = 0; i < 8; i++) graph.addRelationship('a', `n${i}`, 'near');
    graph.addRelationship('a', 'b', 'like');
    const { nodes, edges } = await graph.query('apple', { maxNodes: 4 });
    expect(nodes.map((node) => node.id).slice(0, 2).sort()).toEqual(['a', 'b']);
    expect(nodes).toHaveLength(4);
    expect(edges).toHaveLength(3);
  });

  it('getContext() tells the relations too', async () => {
    const graph = await languages();
    expect(graph.getContext(await graph.query('typescript'))).toContain('TypeScript is a typed superset\nts extends js');
    expect(graph.getContext(await graph.query('typescript', { includeEdges: false }))).not.toContain('extends js');
  });

  it('is the knowledge of an agent, as it is or as graphRag', async () => {
    const graph = await languages();
    for (const knowledge of [graph, { graphRag: graph }]) {
      const server = await startModelServer([{ text: 'JavaScript.' }]);
      const agent = new Agent({ instructions: 'Help', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, verbose: false, knowledge });
      await agent.chat('What does TypeScript extend?').finally(() => server.close());
      expect(JSON.stringify(server.requests[0].messages)).toContain('ts extends js');
    }
    expect((await new RAG({ knowledge: graph }).getCitations('typescript')).map((c) => c.source)).toEqual(['ts', 'js']);
  });

  it('is saved as JSON and goes on from there', async () => {
    const text = JSON.stringify((await languages()).getGraphStore());
    const graph = createGraphRAG({ graphStore: GraphStore.from(JSON.parse(text)) });
    expect((await graph.search('typescript')).map((hit) => hit.content)).toEqual(['TypeScript is a typed superset\nts extends js', 'A language for web pages']);
  });

  it('compares by meaning with an embedding function, also when a vector is all zeros', async () => {
    const graph = createGraphRAG({ embedFn: async (text) => (text === 'nothing' ? [0, 0] : /cat|kitten/.test(text) ? [1, 0] : [0, 1]) });
    await graph.addDocument({ id: 'zero', content: 'nothing' });
    await graph.addDocument({ id: 'dog', content: 'dog' });
    await graph.addDocument({ id: 'cat', content: 'cat' });
    const found = await graph.query('kitten');
    expect([found.nodes[0].id, found.score]).toEqual(['cat', 1]);
  });
});
