/**
 * Cloudflare Worker: Telegram Webhook to GitHub Actions Dispatcher
 * Project: IDX Stock Intelligence - Triple-Engine Quantitative System
 *
 * Responsibilities:
 * 1. Listens for incoming webhook updates from Telegram Bot.
 * 2. Catches commands:
 *    - `/analyze <TICKER> [MODAL]` (or `/analisis`, `/stock`) -> dispatches `deep_agent.yml`
 *    - `/scan [idx80|lq45]` -> dispatches `scanner.yml`
 *    - `/paper` -> dispatches `paper_trade.yml` (status)
 *    - `/paperbuy <TICKER> <PRICE> <LOTS> [SL] [TP]` -> dispatches `paper_trade.yml` (buy)
 *    - `/papersell <TICKER> [PRICE] [LOTS]` -> dispatches `paper_trade.yml` (sell)
 *    - `/paperreset [MODAL]` -> dispatches `paper_trade.yml` (reset)
 * 3. Sends an immediate acknowledgement message back to Telegram.
 * 4. Triggers GitHub Actions workflows via GitHub REST API.
 *
 * Required Cloudflare Worker Environment Variables / Secrets:
 * - BOT_TOKEN: Telegram Bot Token
 * - GITHUB_PAT: Fine-grained GitHub PAT scoped ONLY to this repository with permission
 *   `Actions: Read and write` (no code/contents write permission needed)
 * - GITHUB_REPO: "Owner/Repo" format (e.g. "Gracias-48/Stock-Analysis")
 * - GITHUB_REF: Branch name (Default: "main")
 * - ALLOWED_CHAT_ID: (Required, fail-closed) Your personal Telegram Chat ID
 * - SECRET_TOKEN: (Required, fail-closed) X-Telegram-Bot-Api-Secret-Token verification
 */

export default {
  async fetch(request, env, ctx) {
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    // Fail-closed: refuse all requests unless both SECRET_TOKEN and ALLOWED_CHAT_ID are configured
    const expectedSecret = String(env.SECRET_TOKEN || "").trim();
    const allowedChatId = String(env.ALLOWED_CHAT_ID || "").trim();
    if (!expectedSecret || !allowedChatId) {
      return new Response("Forbidden: Worker security secrets not configured", { status: 403 });
    }

    const headerToken = request.headers.get("X-Telegram-Bot-Api-Secret-Token");
    if (headerToken !== expectedSecret) {
      return new Response("Unauthorized", { status: 403 });
    }

    try {
      const update = await request.json();
      const message = update?.message || update?.edited_message;

      if (!message || !message.text) {
        return new Response("OK", { status: 200 });
      }

      const chatId = message?.chat?.id;
      const text = message.text.trim();

      if (chatId === undefined || chatId === null || String(chatId) !== allowedChatId) {
        if (chatId !== undefined && chatId !== null && env.BOT_TOKEN) {
          await sendTelegramMessage(
            env.BOT_TOKEN,
            chatId,
            "⛔ *Akses Ditolak*\nMaaf, bot ini diset khusus untuk private tracking pemilik repositori."
          );
        }
        return new Response("Forbidden", { status: 403 });
      }

      const helpMatch = text.match(/^\/(?:start|help)(?:@\w+)?$/i);
      const analyzeMatch = text.match(/^\/(?:analyze|analisis|stock)(?:@\w+)?(?:\s+([A-Za-z0-9.]+)(?:\s+([A-Za-z0-9.,]+))?)?$/i);
      const scanMatch = text.match(/^\/scan(?:@\w+)?(?:\s+(idx80|lq45))?$/i);
      const paperStatusMatch = text.match(/^\/paper(?:@\w+)?$/i);
      const paperBuyMatch = text.match(/^\/paperbuy(?:@\w+)?(?:\s+(\S+)(?:\s+(\S+))?(?:\s+(\S+))?(?:\s+(\S+))?(?:\s+(\S+))?)?$/i);
      const paperSellMatch = text.match(/^\/papersell(?:@\w+)?(?:\s+(\S+)(?:\s+(\S+))?(?:\s+(\S+))?)?$/i);
      const paperResetMatch = text.match(/^\/paperreset(?:@\w+)?(?:\s+(\S+))?$/i);

      if (helpMatch) {
        const welcomeText =
          `🤖 *IDX Stock Intelligence — Quantitative Multi-Agent*\n\n` +
          `📌 *Perintah Tersedia:*\n` +
          `• \`/analyze <TICKER> [MODAL]\` — Deep-dive + Time Machine + Lot Sizing BEI.\n` +
          `  _Contoh: \`/analyze BBRI\` atau \`/analyze BBRI 50jt\`_\n` +
          `• \`/scan [idx80|lq45]\` — Pindai breakout 20H, bull flag, reclaim SMA20 & oversold bounce.\n` +
          `• \`/paper\` — Cek status ekuitas, posisi terbuka & win-rate Paper Trade.\n` +
          `• \`/paperbuy <TICKER> <HARGA> <LOT> [SL] [TP]\` — Catat simulasi beli manual.\n` +
          `• \`/papersell <TICKER> [HARGA] [LOT]\` — Tutup simulasi posisi & hitung R-multiple.\n` +
          `• \`/paperreset [MODAL]\` — Reset saldo paper ledger (default Rp 100 jt).`;

        await sendTelegramMessage(env.BOT_TOKEN, chatId, welcomeText);
        return new Response("OK", { status: 200 });
      }

      if (analyzeMatch) {
        const tickerRaw = analyzeMatch[1];
        const budgetRaw = analyzeMatch[2] || "";

        if (!tickerRaw) {
          await sendTelegramMessage(
            env.BOT_TOKEN,
            chatId,
            `⚠️ *Format Perintah Kurang Lengkap*\n\n` +
            `Gunakan: \`/analyze <KODE_SAHAM> [MODAL]\`\n` +
            `Contoh: \`/analyze BBRI\` atau \`/analyze BBRI 50jt\``
          );
          return new Response("OK", { status: 200 });
        }

        const ticker = tickerRaw.toUpperCase();
        const modalNote = budgetRaw ? `\n• 💰 Sizing untuk modal: *${budgetRaw}*` : "";
        const ackText =
          `⏳ *Tim Agen Multi-Agent sedang menganalisis ${ticker}...*\n\n` +
          `Pipeline GitHub Actions sedang berjalan:\n` +
          `• 🔬 Technical, Fundamental, Flow & News Tagging\n` +
          `• ⚔️ Bull vs Bear Debate + Fraksi Harga & Lot Gatekeeper\n` +
          `• ⏱️ Time Machine 10.000x Simulasi + Portfolio Decision${modalNote}\n\n` +
          `_Laporan eksekutif dikirim otomatis dalam 1–2 menit._`;

        await sendTelegramMessage(env.BOT_TOKEN, chatId, ackText);
        const inputs = budgetRaw ? { ticker, budget: budgetRaw } : { ticker };
        ctx.waitUntil(triggerGitHubDispatch(env, "deep_agent.yml", inputs, chatId, `Analisis ${ticker}`));
        return new Response("OK", { status: 200 });
      }

      if (scanMatch) {
        const universe = (scanMatch[1] || "idx80").toLowerCase();
        await sendTelegramMessage(
          env.BOT_TOKEN,
          chatId,
          `📡 *Memindai Pasar BEI (${universe.toUpperCase()})...*\nMencari 20D Breakout, Bull Flag, Reclaim SMA20 & Oversold Bounce.`
        );
        ctx.waitUntil(triggerGitHubDispatch(env, "scanner.yml", { universe }, chatId, `Scanner ${universe.toUpperCase()}`));
        return new Response("OK", { status: 200 });
      }

      if (paperStatusMatch) {
        await sendTelegramMessage(env.BOT_TOKEN, chatId, `💼 *Mengambil status Paper Ledger & harga pasar terkini...*`);
        ctx.waitUntil(triggerGitHubDispatch(env, "paper_trade.yml", { command: "status" }, chatId, "Paper Status"));
        return new Response("OK", { status: 200 });
      }

      if (paperBuyMatch) {
        const [, ticker, price, lots, stop, target] = paperBuyMatch;
        if (!ticker || !price || !lots) {
          await sendTelegramMessage(
            env.BOT_TOKEN,
            chatId,
            `⚠️ *Format Paper Buy:*\n\`/paperbuy <TICKER> <HARGA> <LOT> [SL] [TP]\`\nContoh: \`/paperbuy BBRI 2910 10 2750 3450\``
          );
          return new Response("OK", { status: 200 });
        }
        const inputs = {
          command: "buy",
          ticker: ticker.toUpperCase(),
          price,
          lots,
          stop: stop || "",
          target: target || "",
        };
        await sendTelegramMessage(env.BOT_TOKEN, chatId, `⏳ *Mencatat Paper Buy ${inputs.ticker} (${lots} lot @ ${price})...*`);
        ctx.waitUntil(triggerGitHubDispatch(env, "paper_trade.yml", inputs, chatId, `Paper Buy ${inputs.ticker}`));
        return new Response("OK", { status: 200 });
      }

      if (paperSellMatch) {
        const [, ticker, price, lots] = paperSellMatch;
        if (!ticker) {
          await sendTelegramMessage(
            env.BOT_TOKEN,
            chatId,
            `⚠️ *Format Paper Sell:*\n\`/papersell <TICKER> [HARGA] [LOT]\`\nContoh: \`/papersell BBRI 3250\` atau \`/papersell BBRI\``
          );
          return new Response("OK", { status: 200 });
        }
        const inputs = {
          command: "sell",
          ticker: ticker.toUpperCase(),
          price: price || "",
          lots: lots || "",
        };
        await sendTelegramMessage(env.BOT_TOKEN, chatId, `⏳ *Memproses Paper Sell ${inputs.ticker}...*`);
        ctx.waitUntil(triggerGitHubDispatch(env, "paper_trade.yml", inputs, chatId, `Paper Sell ${inputs.ticker}`));
        return new Response("OK", { status: 200 });
      }

      if (paperResetMatch) {
        const cap = paperResetMatch[1] || "100jt";
        await sendTelegramMessage(env.BOT_TOKEN, chatId, `⏳ *Mereset Paper Ledger (Modal ${cap})...*`);
        ctx.waitUntil(triggerGitHubDispatch(env, "paper_trade.yml", { command: "reset", ticker: cap }, chatId, "Paper Reset"));
        return new Response("OK", { status: 200 });
      }

      return new Response("OK", { status: 200 });
    } catch (err) {
      console.error("Worker error:", err);
      return new Response("OK", { status: 200 });
    }
  },
};

async function sendTelegramMessage(botToken, chatId, text) {
  if (!botToken || !chatId) return;

  const url = `https://api.telegram.org/bot${botToken}/sendMessage`;
  try {
    await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chat_id: chatId,
        text: text,
        parse_mode: "Markdown",
        disable_web_page_preview: true,
      }),
    });
  } catch (e) {
    console.error("Failed to send telegram message:", e);
  }
}

async function triggerGitHubDispatch(env, workflowFile, inputs, chatId, label) {
  const repo = env.GITHUB_REPO || "Gracias-48/Stock-Analysis";
  const ref = env.GITHUB_REF || "main";
  const pat = env.GITHUB_PAT;

  if (!pat) {
    console.error("GITHUB_PAT is missing in environment variables!");
    await sendTelegramMessage(
      env.BOT_TOKEN,
      chatId,
      `❌ *Gagal Memicu ${label}*\nVariabel \`GITHUB_PAT\` belum disetel pada Cloudflare Worker Secrets.`
    );
    return;
  }

  const url = `https://api.github.com/repos/${repo}/actions/workflows/${workflowFile}/dispatches`;

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Accept": "application/vnd.github+json",
        "Authorization": `Bearer ${pat}`,
        "User-Agent": "Cloudflare-Worker-Telegram-Bot",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ref, inputs }),
    });

    if (response.status === 204) {
      console.log(`Successfully dispatched ${workflowFile} for ${label}`);
    } else {
      const errorText = await response.text();
      console.error(`GitHub API error (${response.status}):`, errorText);
      await sendTelegramMessage(
        env.BOT_TOKEN,
        chatId,
        `⚠️ *Gagal Memulai Workflow (${workflowFile})*\n` +
        `Status: ${response.status}\nRespon: \`${errorText.slice(0, 150)}\``
      );
    }
  } catch (err) {
    console.error("Failed to trigger GitHub dispatch:", err);
    await sendTelegramMessage(
      env.BOT_TOKEN,
      chatId,
      `❌ *Terjadi Kesalahan Koneksi*\nTidak dapat menghubungi GitHub Actions API: ${err.message}`
    );
  }
}
