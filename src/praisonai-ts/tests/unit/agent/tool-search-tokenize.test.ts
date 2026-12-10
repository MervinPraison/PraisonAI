import { searchCatalog } from '../../../src/agent/features/tool-search';

const tool = (name: string, description: string) => ({
  type: 'function' as const,
  function: { name, description, parameters: { type: 'object', properties: {} } },
});

describe('searchCatalog with non-Latin descriptions', () => {
  const deferrable = [
    tool('get_weather', '도시의 현재 날씨와 기온을 조회합니다'),
    tool('get_exchange_rate', '두 통화 사이의 환율을 조회합니다'),
    tool('translate_text', '文章を別の言語に翻訳します'),
    tool('summarize_document', '生成文档的简短摘要'),
    tool('book_table', 'Réserver une table au café'),
  ];

  it.each([
    ['서울 날씨 알려줘', 'get_weather'],
    ['원화 달러 환율', 'get_exchange_rate'],
    ['英語に翻訳したい', 'translate_text'],
    ['总结这个文档', 'summarize_document'],
    ['réserver café', 'book_table'],
    ['re\u0301server cafe\u0301', 'book_table'],
  ])('finds the tool for %s', (query, expected) => {
    const results = searchCatalog(deferrable, query, 5);
    expect(results.length).toBeGreaterThan(0);
    expect(results[0].name).toBe(expected);
  });

  it('normalizes partial matches in the substring fallback', () => {
    const results = searchCatalog([tool('book_table', 'Réserver une table au café')], 'fe\u0301');
    expect(results.map(({ name }) => name)).toEqual(['book_table']);
  });

  it('keeps distinctive terms ranked when descriptions share common bigrams', () => {
    const tools = [
      tool('exchange', '환율을 조회합니다'),
      tool('weather', '날씨를 조회합니다'),
      tool('news', '뉴스를 조회합니다'),
    ];
    const results = searchCatalog(tools, 'weather 조회합니다');
    expect(results[0]?.name).toBe('weather');
  });

  it('keeps ASCII matching', () => {
    const results = searchCatalog(
      [
        tool('stock_tool', 'Get stock market data'),
        tool('weather_tool', 'Get current weather'),
        tool('news_tool', 'Read the latest headlines'),
      ],
      'stock prices',
      5,
    );
    expect(results[0].name).toBe('stock_tool');
  });

  it('ranks a word in a tool name alongside description matches', () => {
    const tools = [
      tool('mcp_weather', 'Current conditions'),
      tool('mcp_news', 'Weather-related news'),
    ];
    expect(searchCatalog(tools, 'weather').map(({ name }) => name).sort())
      .toEqual(['mcp_news', 'mcp_weather']);
    expect(searchCatalog(tools, 'mcp_weather', 1).map(({ name }) => name))
      .toEqual(['mcp_weather']);
  });
});
