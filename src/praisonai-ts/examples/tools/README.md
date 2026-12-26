# Tool Examples

This directory contains examples of using various tools from the PraisonAI package.

## Available Examples

### ArXiv Tools
File: `arxiv-tools.ts`

Demonstrates how to:
- Search for academic papers on ArXiv
- Display paper information (title, authors, summary)
- Download papers as PDF files

To run:
```bash
npx tsx examples/tools/arxiv-tools.ts
```

The PDF is saved in the folder `downloads` below the one you run the command in.

## Usage in Your Code

You can use these tools in your own code by importing them from the package:

```typescript
import { ArxivSearchTool, ArxivDownloadTool } from 'praisonai';

// Create tool instances
const searchTool = new ArxivSearchTool();
const downloadTool = new ArxivDownloadTool();

// Search for papers
const papers = await searchTool.execute({ query: 'your search query', maxResults: 5 });

// Download a paper
const pdfBuffer = await downloadTool.execute({ paperId: papers[0].id });
```
