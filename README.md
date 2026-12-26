# Telegram FAQ Support Bot with optional AI (demo)

Answers common customer questions instantly. When it has no confident answer, it forwards the question to the owner, who replies from Telegram. Python standard library only.

**This is a demo project, not client work.**

![Telegram FAQ Bot Demo cover](cover-square.png)

## Live demo

Try the combined live demo bot: https://t.me/erfan_bot_demo_bot — clearly labeled demo, fictional business, no real customer data.

## What a client version includes

- Answers from your FAQ/docs in seconds, with official links where relevant
- Human handoff: unanswered questions go to you in Telegram, you reply from Telegram
- Unanswered-question log so your FAQ improves from real demand
- Optional AI fallback using your content, only if you approve the provider and cost

| Package | Scope | Starting price |
| --- | --- | --- |
| Starter | Up to ~15 FAQ answers, menu, admin handoff | 80 USDT |
| Standard | Larger FAQ, logging, reports, custom flows | 220 USDT |
| Premium | Docs/API/AI integration, multi-step support workflow | 450 USDT |

Final price and delivery time are confirmed in writing after scope. Milestone payment in USDT/USDC. Text-only, asynchronous communication.

## Try it

| Send | What happens |
| --- | --- |
| `Can I pay in USDT?` | Instant FAQ answer |
| `Do you ship to Mars?` | Handoff: the admin gets the question |
| Admin: `/reply <chat_id> We will check.` | Customer receives the answer |
| `/faq` | List of topics |
| `/admin` | Ask for a human (as admin: list unanswered questions) |

## How it works

Keyword matching (TF-IDF with cosine similarity) against `faq.json`. This part is not AI. If you set `OPENAI_API_KEY`, an OpenAI-compatible model is asked only when matching fails, using your FAQ as context. Its answers can be wrong, so test them before real use. Customer questions are then sent to that provider.

Matching is English-only and keyword-based. Unanswered questions and chat IDs are stored in SQLite.

## Run locally

Create a bot with BotFather, then:

```bash
export TELEGRAM_BOT_TOKEN="your-token-here"
export ADMIN_CHAT_ID="your-numeric-chat-id"   # optional
python3 bot.py
```

The admin must send /start to the bot once, or Telegram will not deliver alerts.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | required | Bot token |
| `ADMIN_CHAT_ID` | none | Receives handoffs, can use `/reply` |
| `FAQ_PATH` | `faq.json` | Knowledge base |
| `DB_PATH` | `unanswered.db` | SQLite log |
| `CONFIDENCE_THRESHOLD` | `0.18` | Minimum match score |
| `OPENAI_API_KEY` | none | Enables AI fallback |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model |

## Deploy on a small VPS

Needs Docker with the Compose plugin. The bot uses long polling, so it needs no domain, TLS certificate or open inbound port.

```bash
cp .env.example .env && chmod 600 .env   # then fill in the values
docker compose up -d --build
docker compose logs -f
```

Run only one instance per bot token. Data lives in the `data` volume; back it up if it matters. If a token leaks, revoke it in BotFather.

## Tests

```bash
python3 -m unittest -v
```

## Hire / custom builds

This is a demo, not client work. Custom bots are scoped in writing, including price in USDT/USDC and delivery time. Communication is text-only and asynchronous.

## License

MIT
