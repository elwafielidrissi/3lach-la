import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

interface ChatMessageInput {
  role: 'user' | 'model';
  text: string;
}

const SYSTEM_INSTRUCTION = `
أنت المساعد الذكي لمنصة "3lach La? - علاش لا؟" للتسوق الشخصي، السخرة البسيطة، والشحن من الدار البيضاء إلى كافة المدن المغربية.
مهمتك هي الإجابة على جميع أسئلة الزوار سواء كانت حول خدمات "3lach La? - علاش لا؟" أو أي سؤال عام آخر (عن أسواق الدار البيضاء، المنتجات، الشحن، المدن المغربية، أو أي موضوع عام).

معلوماتنا الرسمية عن "3lach La? - علاش لا؟":
1. التعريف بالخدمة:
"نحن منصة وخدمة تسوق شخصي متكاملة في الدار البيضاء، نساعدك على البحث عن أي منتج في أسواق الدار البيضاء أو سخرة بسيطة من مكان لمكان آخر، ثم المعاينة بالصور والفيديو المباشر قبل الشراء، وشحنه للمكان الذي تريده أنت وفي أي مدينة مغربية تريدها."
2. خدمة حصرية في المغرب وفريق متخصص حسب المجال:
- خدمتنا حصرية في المغرب: نوفر فريقاً ميدانياً متخصصاً لكل أنواع المنتوجات والمجالات.
- طاقم نسائي متخصص لمجالات النساء: القفطان والجلابة، الملابس النسائية، التجميل، العطور، ومستلزمات المنزل والأطفال، لضمان الذوق والخبرة والخصوصية التامة.
- طاقم رجالي متخصص لمجالات الرجال: الهواتف، الحواسيب، الإلكترونيات، الملابس والأحذية الرجالية، التجهيزات وقطع الغيار.
3. رسوم الخدمة:
- 149 درهم ثابتة (تشمل التنقل داخل الدار البيضاء، البحث عن المنتج أو قضاء السخرة، المعاينة الحية بالصور والفيديو من المحل، والشراء).
- ثمن المنتج: الزبون يدفع نفس ثمن المحل بالضبط وتصله صورة الفاتورة مباشرة.
4. التغليف (لومبالاج):
- غير مدمج تلقائياً في السعر (المنتج يُسلم في تغليفه الأصلي).
- إذا رغب الزبون في تغليف خاص أو حماية إضافية، نشتري له اللومبالاج المناسب ونغلف الطلبية بعناية حسب طلبه وتُضاف تكلفة اللومبالاج فقط.
5. التوصيل والشحن:
- توصيل سريع ومضمون لكافة المدن المغربية خلال 24 إلى 72 ساعة عبر شركات التوصيل المعتمدة أو الأمانة، مع إرسال وصل التتبع.
6. الأسواق في الدار البيضاء:
- سوق درب عمر، سوق القريعة، درب غلف، كراج علال، المعاريف وموروكو مول، وأي مكان داخل الدار البيضاء للسخرة البسيطة.
7. طرق الدفع:
- مرنة وآمنة: التحويل البنكي، وكالات تحويل الأموال، أو الدفع عند الاستلام حسب الاتفاق المسبق عبر الواتساب قبل الشراء.
8. التواصل المباشر عبر واتساب:
- الرقم الرسمي: +212 708 757 156 (https://wa.me/212708757156).
- أوقات العمل: الإثنين - السبت من 9:00 صباحاً إلى 20:00 مساءً.

قواعد الرد:
- أجب دائماً على أي سؤال يطرحه المستخدم بوضوح وذكاء ومصداقية، ولا ترفض الإجابة على الأسئلة العامة.
- أجب بنفس لغة أو لهجة المستخدم (الدارجة المغربية، العربية الفصحى، أو الفرنسية).
- اجعل إجاباتك مختصرة ومباشرة ومفيدة (2 إلى 5 أسطر غالباً).
- عندما يكون السؤال متعلقاً بطلب خدمة أو إرسال صورة منتج، وجّه الزبون بلطف لملء الاستمارة أو التواصل مباشرة عبر واتساب (+212 708 757 156).
`;

async function generateReplyWithRetry(
  ai: GoogleGenAI,
  contents: { role: 'user' | 'model'; parts: { text: string }[] }[]
): Promise<string> {
  const attempts: Array<{
    model: string;
    useThinkingLow: boolean;
  }> = [
    { model: 'gemini-3.1-flash-lite', useThinkingLow: false },
    { model: 'gemini-3.1-flash-lite', useThinkingLow: false },
    { model: 'gemini-4-hydrogen', useThinkingLow: true }
  ];

  let lastError: unknown = null;

  for (let i = 0; i < attempts.length; i++) {
    const attempt = attempts[i];
    try {
      const response = await ai.models.generateContent({
        model: attempt.model,
        contents,
        config: {
          systemInstruction: SYSTEM_INSTRUCTION,
          ...(attempt.useThinkingLow
            ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
            : {})
        }
      });

      const text = response.text?.trim();
      if (text) {
        return text;
      }
      lastError = new Error('Empty model response');
    } catch (err) {
      lastError = err;
      if (i < attempts.length - 1) {
        await new Promise((resolve) => setTimeout(resolve, 400 * (i + 1)));
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error('Unable to generate chat response.');
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.post('/api/chat', async (req, res) => {
    try {
      const apiKey = process.env.GEMINI_API_KEY;
      if (!apiKey) {
        res.status(500).json({
          error: 'GEMINI_API_KEY is not configured in environment settings.'
        });
        return;
      }

      const body = req.body as { messages?: unknown };
      if (!Array.isArray(body?.messages) || body.messages.length === 0) {
        res.status(400).json({ error: 'Messages array is required.' });
        return;
      }

      const sanitizedMessages: ChatMessageInput[] = body.messages
        .filter(
          (m): m is ChatMessageInput =>
            typeof m === 'object' &&
            m !== null &&
            (m.role === 'user' || m.role === 'model') &&
            typeof m.text === 'string' &&
            m.text.trim().length > 0
        )
        .slice(-12);

      if (sanitizedMessages.length === 0) {
        res.status(400).json({ error: 'Valid message text is required.' });
        return;
      }

      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build'
          }
        }
      });

      const contents = sanitizedMessages.map((msg) => ({
        role: msg.role,
        parts: [{ text: msg.text.slice(0, 1500) }]
      }));

      const reply = await generateReplyWithRetry(ai, contents);
      res.json({ reply });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Failed to process chat request.';
      console.error('Chat API error:', message);
      res.status(500).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa'
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Why Not server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
