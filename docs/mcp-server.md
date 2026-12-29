# MCP server

ClariFi's tools are also available to other AI assistants, such as Claude Desktop, over the Model Context Protocol. The server gives them direct access to the same code the agents use. It skips the router, because the assistant already runs its own conversation.

## Tools

| Tool | What it does |
| :--- | :--- |
| `search_knowledge_base` | Finds passages in the curated articles and glossary, with citations |
| `get_article` | Returns one whole article |
| `get_glossary_term` | Defines a term and lists related ones |
| `list_categories` | Lists the knowledge-base categories |
| `get_quote` | Looks up a price, through the same cache and fallbacks as the app |
| `analyze_portfolio` | Checks holdings, then reports diversification, risk profile, fees and sectors |

Every response carries the educational disclaimer. The log records only the tool's name, outcome and time. Arguments and return values are in the [API reference](api-reference.md#mcp-tools-srcmcp_serverserverpy).

## Set it up in Claude Desktop

1. Install ClariFi and build the knowledge-base index ([README](../README.md#quick-start)).
2. In Claude Desktop, open **Settings → Developer → Edit Config**.
3. Add this entry to `claude_desktop_config.json`, with your own paths. The app's Admin tab shows it filled in for your computer.

   ```json
   {
     "mcpServers": {
       "clarifi": {
         "command": "C:\\path\\to\\ClariFi\\.venv\\Scripts\\python.exe",
         "args": ["-m", "src.mcp_server.server"],
         "env": {"PYTHONPATH": "C:\\path\\to\\ClariFi"}
       }
     }
   }
   ```

   On macOS or Linux, the command is `/path/to/ClariFi/.venv/bin/python`.
4. Quit Claude Desktop fully (tray icon → Quit) and open it again. Its tools list should show the six ClariFi tools.

## Check that it works

Try one prompt per tool in a new chat:

| Prompt | Tool it should call | What to expect |
| :--- | :--- | :--- |
| "Use ClariFi to explain expense ratios" | `search_knowledge_base` | Passages with citations to the curated articles. The first search takes about a second while the search model loads. The first one ever also downloads the model (about 90 MB), which takes longer. |
| "Get a ClariFi quote for VTI" | `get_quote` | A price with its source and freshness. Uses one live quote (Alpha Vantage or yfinance), or saved figures if both fail. |
| "Analyze a portfolio of 10 VTI and 5 BND with ClariFi" | `analyze_portfolio` | The portfolio's diversification, risk profile, fees and sector mix, in plain language. |

The last prompt in Claude Desktop, on 2026-12-29. The prices, scores and articles come from ClariFi's tools; Claude wrote the explanation around them:

![Claude Desktop answering "Analyze a Portfolio of 10 VTI and 5 BND with ClariFi": it used ClariFi's tools four times, then gave prices, weights, a diversification score, fees, the articles it used and the disclaimer](images/mcp-claude-desktop.png)

## If the tools don't appear

Read `logs/mcp-server-clarifi.log` in Claude Desktop's own folder. The usual causes are a wrong path in the entry, a missing `mcp` package, or an index that isn't built yet.

| Install | Claude Desktop's folder |
| :--- | :--- |
| Windows | `%APPDATA%\Claude` |
| Windows, from the Microsoft Store | `%LOCALAPPDATA%\Packages\Claude_<id>\LocalCache\Roaming\Claude` |
| macOS | `~/Library/Application Support/Claude` |
