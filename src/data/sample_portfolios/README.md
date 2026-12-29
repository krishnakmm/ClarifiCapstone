# Sample portfolios

Twenty-one made-up portfolios for trying out and testing portfolio analysis. Each one mixes stocks, ETFs, mutual funds and cash differently, and its file name says what's in it.

**The prices are illustrative.** They're plausible round numbers, not live quotes, and they go stale. Anything that shows these portfolios to a user must say the prices are examples.

The app's Portfolio tab lists them (by title, from the file name) and loads them through `src/agents/portfolio.py`, and its upload section lets you download any of them as a starting point.

## Format

Each file is a CSV with one row per holding:

| Column | Required | Meaning | Example |
| :--- | :---: | :--- | :--- |
| `ticker` | yes | Ticker symbol | `VTI` |
| `quantity` | yes | Shares held, above 0; mutual funds can be fractional | `100` |
| `price` | yes | Illustrative price per share in USD, 0 or more; money market is `1.00` | `320.00` |
| `asset_class` | yes | `us_equity`, `intl_equity`, `bond`, `real_estate`, `cash` or `other` | `us_equity` |
| `asset_type` | yes | `stock`, `fund` or `cash` | `fund` |
| `sector` | no | One of 11 sectors (below); blank for broad, bond, mixed and cash funds | `Technology` |
| `name` | no | Full name of the holding | `Vanguard Total Stock Market ETF` |
| `expense_ratio_pct` | no | Annual fund fee in percent (`0.03` means 0.03%); blank for stocks | `0.03` |

How holdings are classified:

- **Stocks** are `us_equity`, except real-estate investment trusts (O, PLD, AMT, SPG), which are `real_estate`.
- **ETFs and mutual funds** are `fund`, classed by what they mainly hold.
- **Money market funds** are `cash` for both columns.
- **`other`** covers funds that mix asset classes or hold something else: balanced and target-date funds (VWELX, VWIAX, VFIFX), whole-world and global funds (VT, ICLN), crypto (IBIT, ETHA) and gold (IAU).
- **Expense ratios** are approximate published figures, illustrative like the prices.

**Sectors**: Technology, Communication Services, Consumer Discretionary, Consumer Staples, Health Care, Financials, Energy, Industrials, Materials, Utilities, Real Estate. Every stock has one. A fund has one only if it holds a single sector (XLK, XLF, XLE, XLV, XLY, XLI, VNQ); broad funds stay blank, because ClariFi doesn't know what's inside them. So a fund that leans on one sector without being a sector fund, such as QQQ (about half technology), adds no sector weight.

## The portfolios

Totals are quantity × price, rounded.

| File | What's in it | Holdings | About |
| :--- | :--- | :---: | ---: |
| [conservative.csv](conservative.csv) | Mostly bonds and short-term Treasuries, a little stock, cash | 6 | $61k |
| [balanced.csv](balanced.csv) | US and international stock ETFs, bonds, two stocks, a balanced fund, cash | 7 | $77k |
| [growth.csv](growth.csv) | QQQ, a growth ETF, NVDA, MSFT, AMZN, TSLA, a growth fund | 7 | $81k |
| [three_fund_classic.csv](three_fund_classic.csv) | The three-fund portfolio: VTI, VXUS, BND | 3 | $73k |
| [dividend_income_builder.csv](dividend_income_builder.csv) | Dividend ETFs (SCHD, VYM) and dividend stocks (KO, PG, PEP, JNJ, O) | 7 | $58k |
| [big_tech_concentrated.csv](big_tech_concentrated.csv) | Six big tech stocks and nothing else | 6 | $82k |
| [retiree_income_ladder.csv](retiree_income_ladder.csv) | Income and bond mutual funds, inflation-protected and muni bonds, dividends, a large cash reserve | 6 | $236k |
| [target_date_set_and_forget.csv](target_date_set_and_forget.csv) | One 2050 target-date fund plus cash | 2 | $85k |
| [index_mutual_fund_core.csv](index_mutual_fund_core.csv) | Four index mutual funds: total market, S&P 500, international, bonds | 4 | $121k |
| [zero_fee_index_trio.csv](zero_fee_index_trio.csv) | Fidelity ZERO total market and international funds, a bond fund, cash | 4 | $77k |
| [global_explorer.csv](global_explorer.csv) | World, developed and emerging markets, Japan, India, a little S&P 500 | 6 | $48k |
| [green_future_esg.csv](green_future_esg.csv) | ESG ETFs, clean energy, NEE, ENPH, TSLA | 6 | $32k |
| [real_estate_landlord.csv](real_estate_landlord.csv) | VNQ and four real-estate stocks, a few bonds | 6 | $37k |
| [first_paycheck_starter.csv](first_paycheck_starter.csv) | A first investor: five shares of VOO, three of AAPL, mostly cash | 3 | $5k |
| [healthcare_heavy.csv](healthcare_heavy.csv) | XLV and five healthcare stocks | 6 | $47k |
| [all_eggs_one_basket.csv](all_eggs_one_basket.csv) | About 96% in one stock (TSLA) | 3 | $83k |
| [sector_sampler.csv](sector_sampler.csv) | Six sector ETFs: tech, financials, energy, healthcare, consumer, industrials | 6 | $47k |
| [bond_bunker.csv](bond_bunker.csv) | Almost all bonds: aggregate, long and short Treasuries, munis, a bond fund | 6 | $104k |
| [small_cap_value_tilt.csv](small_cap_value_tilt.csv) | Total market plus small-cap value ETFs, some bonds | 5 | $74k |
| [crypto_curious.csv](crypto_curious.csv) | S&P 500 plus Bitcoin and Ethereum ETFs, COIN, some bonds | 5 | $33k |
| [blue_chip_and_gold.csv](blue_chip_and_gold.csv) | Established large companies, a gold ETF, dividend growers | 7 | $61k |

`conservative`, `balanced` and `growth` are the simplest three to start with.

## Deliberately lopsided

Some samples are built to trigger the warnings an educational coach should give. Sector shares are of the equity holdings; at the default 35% threshold, five samples are flagged.

- **Single-stock concentration:** `all_eggs_one_basket` (one stock is 96% of the portfolio), `first_paycheck_starter` (one stock is 14% of a small portfolio).
- **Sector concentration (flagged):** `all_eggs_one_basket` (Consumer Discretionary 97%), `big_tech_concentrated` (Technology 57%), `blue_chip_and_gold` (Financials 47%), `healthcare_heavy` (Health Care 100%), `real_estate_landlord` (Real Estate 100%).
- **Hidden sector tilt:** `growth` shows Technology at only 25%, because QQQ and VUG are broad funds with a blank sector, though they lean on technology.
- **Very little or no stock:** `bond_bunker`, `conservative`.
- **A quarter in cash:** `first_paycheck_starter`.
- **Speculative holdings:** `crypto_curious`.
- **All in one fund:** `target_date_set_and_forget`, which is diversified even though it holds a single fund.

## Adding a sample

1. Use the columns above, with a header row and the classification rules above; name the file in `snake_case` after its mix.
2. Use real tickers and names, round illustrative prices, and 2–8 holdings.
3. Give every stock and sector fund its sector; leave other funds and cash blank.
4. Add a row to the table above, and to the lopsided list if it's built to trigger a warning.
