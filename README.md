# Telegram AI/FAQ Support Bot Demo

![Telegram AI FAQ Bot Demo cover](cover-square.png)


A clearly labeled **demo project, not client work**. It shows a small,
testable Telegram support bot for online and crypto businesses: instant
answers from a local FAQ knowledge base, an honest admin handoff when the
bot is unsure, and an optional AI fallback.

Built with the Python standard library only — no packages to install.

## Features

- `/start`, `/help`, and `/faq` commands
- Free-text questions answered from `faq.json` with TF-IDF-like keyword
  matching (pricing, delivery, USDT/USDC payment, support hours, refunds,
  and more sample topics)
- Confidence threshold: below it, the bot does not guess — it logs the
  question to SQLite and replies with an admin handoff message
- `/admin` lets a user request a human; the admin chat can list recent
  unanswered questions and receives handoff alerts
- Optional OpenAI-compatible API fallback, configured **only** through
  environment variables. With no API key set, the bot gracefully falls
  back to FAQ answers and admin handoff

## Run locally

1. Create a bot with BotFather and copy its token.
2. Set the token in your environment (never commit it to Git):

   ```bash
   export TELEGRAM_BOT_TOKEN="your-token-here"
   export ADMIN_CHAT_ID="your-chat-id"   # optional
   python3 bot.py
   ```

3. Message your bot: try `/faq`, then ask "How much does it cost?" or
   "Can I pay in USDT?"

### Optional AI fallback

```bash
export OPENAI_API_KEY="your-key-here"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # any OpenAI-compatible API
export OPENAI_MODEL="gpt-4o-mini"
```

The LLM is only consulted when FAQ matching is below the confidence
threshold, and it is instructed to answer from the FAQ knowledge base.

### Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | — (required) | Bot token from BotFather |
| `ADMIN_CHAT_ID` | — | Receives handoff alerts; can run `/admin` |
| `FAQ_PATH` | `faq.json` | FAQ knowledge base file |
| `DB_PATH` | `unanswered.db` | SQLite log of unanswered questions |
| `CONFIDENCE_THRESHOLD` | `0.18` | Minimum FAQ match score (0–1) |
| `OPENAI_API_KEY` | — | Enables the optional AI fallback |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |

Edit `faq.json` to adapt questions, keywords, and answers to a business.

## Tests

```bash
python3 -m unittest test_bot -v
```

## Custom builds

Starter FAQ/menu bots, support/order flows with admin notifications and
reports, and API/AI integrations can be scoped in writing before work
starts. Communication is text-only and asynchronous.


## License

MIT
