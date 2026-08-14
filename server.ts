import express from 'express';
import path from 'path';
import dotenv from 'dotenv';
import { GoogleGenAI, Type } from '@google/genai';
import { createServer as createViteServer } from 'vite';

dotenv.config();

const app = express();
const PORT = 3000;

// High body limits for voice recording base64 payloads
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// Lazy/Safe GenAI initialization
function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY 환경변수가 설정되지 않았습니다.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// Allowed models according to Gemini API guidance
const FALLBACK_MODELS = ['gemini-3.7-flash', 'gemini-flash-latest', 'gemini-3.1-flash-lite'];

/**
 * Execute generateContent with exponential backoff retries and model fallback chain
 */
async function generateWithRetryAndFallback(params: {
  contents: any;
  config?: any;
  models?: string[];
  maxRetriesPerModel?: number;
}) {
  const models = params.models || FALLBACK_MODELS;
  const maxRetries = params.maxRetriesPerModel ?? 2;
  const ai = getGeminiClient();

  let lastError: any = null;

  for (const model of models) {
    for (let attempt = 1; attempt <= maxRetries; attempt++) {
      try {
        console.log(`[Gemini API] Requesting model: ${model} (attempt ${attempt}/${maxRetries})`);
        const response = await ai.models.generateContent({
          model,
          contents: params.contents,
          config: params.config,
        });

        if (response && (response.text !== undefined || (response.candidates && response.candidates.length > 0))) {
          console.log(`[Gemini API] Success with model: ${model}`);
          return { response, modelUsed: model };
        }
      } catch (err: any) {
        lastError = err;
        const errCode = err?.status || err?.code || '';
        const errMsg = err?.message || String(err);
        console.warn(`[Gemini API Warning] Model ${model} Attempt ${attempt} failed:`, errCode, errMsg);

        const isTransient =
          errCode === 503 ||
          errCode === 429 ||
          errCode === 500 ||
          errMsg.includes('503') ||
          errMsg.includes('429') ||
          errMsg.includes('UNAVAILABLE') ||
          errMsg.includes('high demand') ||
          errMsg.includes('overloaded') ||
          errMsg.includes('resource exhausted') ||
          errMsg.includes('fetch failed');

        if (attempt < maxRetries && isTransient) {
          // Exponential backoff with jitter: (attempt * 1000ms) + random(400ms)
          const delay = attempt * 1000 + Math.floor(Math.random() * 400);
          console.log(`[Gemini API] Retrying in ${delay}ms...`);
          await new Promise((resolve) => setTimeout(resolve, delay));
        } else {
          // Break to try next model in fallback list
          break;
        }
      }
    }
  }

  throw lastError || new Error('모든 AI 모델 호출에 실패했습니다.');
}

/**
 * Intelligent Rule-based Heuristic Analyzer (Safe Fallback if all AI models are unavailable)
 */
function heuristicConsultationFallback(text: string) {
  // 1. Phone extraction
  const phoneMatch = text.match(/010[-. ]?\d{3,4}[-. ]?\d{4}/);
  const phone = phoneMatch ? phoneMatch[0].replace(/[-. ]/g, '-') : '미상';

  // 2. Grade extraction
  let grade = '미상';
  const gradeMatches = [
    { pattern: /초등학교\s*([1-6])학년?|초\s*([1-6])\b|초등\s*([1-6])학년?/i, prefix: '초' },
    { pattern: /중학교\s*([1-3])학년?|중\s*([1-3])\b|중등\s*([1-3])학년?/i, prefix: '중' },
    { pattern: /고등학교\s*([1-3])학년?|고\s*([1-3])\b|고등\s*([1-3])학년?/i, prefix: '고' },
  ];
  for (const gm of gradeMatches) {
    const match = text.match(gm.pattern);
    if (match) {
      const num = match[1] || match[2] || match[3];
      grade = `${gm.prefix}${num}`;
      break;
    }
  }

  // 3. Student / Parent name heuristic
  let student_name = '미상';
  let parent_name = '학부모님';

  const studentNameMatch = text.match(/([가-힣]{2,4})\s*(학생|이|가|는|은|의\s*(엄마|어머니|아빠|학부모))/);
  if (studentNameMatch) {
    const rawName = studentNameMatch[1];
    if (!['학부모', '어머니', '어머님', '아버님', '선생님', '상담실', '원장님'].includes(rawName)) {
      student_name = rawName;
    }
  }

  if (text.includes('엄마') || text.includes('어머니') || text.includes('어머님')) {
    parent_name = '어머님';
  } else if (text.includes('아빠') || text.includes('아버지') || text.includes('아버님')) {
    parent_name = '아버님';
  }

  // 4. Course extraction
  const courses: string[] = [];
  if (/파이썬|python/i.test(text)) courses.push('파이썬');
  if (/엔트리|entry/i.test(text)) courses.push('엔트리');
  if (/스크래치|scratch/i.test(text)) courses.push('스크래치');
  if (/c\+\+|c언어|알고리즘/i.test(text)) courses.push('C++ 알고리즘');
  if (/정보올림피아드|정올/i.test(text)) courses.push('정보올림피아드');
  if (/인공지능|ai|데이터/i.test(text)) courses.push('인공지능(AI)');
  if (/웹|앱|자바스크립트/i.test(text)) courses.push('웹/앱 개발');
  if (/로봇|아두이노/i.test(text)) courses.push('로봇/아두이노');
  const interest_course = courses.length > 0 ? courses.join(', ') : '코딩 기초 과정';

  // 5. Current level
  let current_level = '미상';
  if (/처음|초보|경험\s*없/i.test(text)) {
    current_level = '코딩 입문/초보 (경험 없음)';
  } else if (/(\d+)\s*(개월|년)/.test(text)) {
    const durMatch = text.match(/(\d+\s*(?:개월|년)[^,\.\n]*)/);
    current_level = durMatch ? durMatch[1].trim() : '이전 코딩 학습 경험 있음';
  }

  // 6. Schedule
  let preferred_schedule = '미상';
  const schedKeywords: string[] = [];
  if (text.includes('평일')) schedKeywords.push('평일');
  if (text.includes('주말') || text.includes('토요일') || text.includes('일요일')) schedKeywords.push('주말/토요일');
  if (text.includes('오전')) schedKeywords.push('오전');
  if (text.includes('오후') || text.includes('저녁')) schedKeywords.push('오후/저녁');
  if (schedKeywords.length > 0) {
    preferred_schedule = schedKeywords.join(' ');
  }

  // 7. Inquiry and summary
  const cleanLines = text
    .split(/[\n\r]+/)
    .map((l) => l.trim())
    .filter((l) => l.length > 5);
  const inquiry = cleanLines.length > 0 ? cleanLines[0] : '수업 일정 및 과정 등록 문의';
  const summary = `${grade !== '미상' ? grade + ' ' : ''}${student_name !== '미상' ? student_name + ' 학생 ' : ''}${interest_course} 관련 전화 상담입니다. 문의사항: ${inquiry}`;
  const follow_up = '시간표 및 커리큘럼 확인 후 학부모님께 문자 발송 및 재상담 일정 조율';

  return {
    student_name,
    grade,
    parent_name,
    phone,
    interest_course,
    current_level,
    inquiry,
    preferred_schedule,
    summary,
    follow_up,
  };
}

/**
 * Fallback message generator if API is temporarily unavailable
 */
function generateFallbackMessage(params: {
  studentName?: string;
  parentName?: string;
  grade?: string;
  interestCourse?: string;
  status?: string;
  academyName?: string;
}) {
  const academy = params.academyName || '아이디어큐브코딩학원';
  const student = params.studentName && params.studentName !== '미상' ? params.studentName : '학생';
  const parent = params.parentName && params.parentName !== '미상' ? params.parentName : '학부모님';
  const course = params.interestCourse && params.interestCourse !== '미상' ? params.interestCourse : '코딩 과정';
  const status = params.status || '신규상담';

  let subject = `[${academy}] ${student} 학생 상담 안내`;
  let body = '';

  if (status.includes('체험') || status === '체험예정') {
    subject = `[${academy}] ${student} 학생 무료 1:1 진단 & 체험수업 안내`;
    body = `안녕하세요, ${parent}!\n${academy}입니다.\n\n${student} 학생의 맞춤형 ${course} 체험수업 및 학습 역량 진단이 예약되었습니다.\n\n■ 준비물: 필기도구 (노트북/교구 학원 제공)\n■ 위치: 학원 상담실\n\n수업 전 궁금하신 사항이나 일정 변경은 언제든 연락 부탁드립니다.\n감사합니다.\n\n- ${academy} 상담실 드림`;
  } else if (status.includes('등록')) {
    subject = `[${academy}] ${student} 학생 입학을 진심으로 환영합니다!`;
    body = `안녕하세요, ${parent}!\n창의적 문제해결력의 시작, ${academy}입니다.\n\n${student} 학생의 ${course} 첫 수업 등록이 완료되었습니다. 아이가 코딩을 통해 논리적 사고력과 자신감을 키울 수 있도록 정성을 다해 지도하겠습니다.\n\n■ 첫 수업 일정: 별도 안내 문자 참고\n■ 문의: ${academy} 상담실\n\n감사합니다!`;
  } else {
    subject = `[${academy}] ${student} 학생 ${course} 상담 감사 안내`;
    body = `안녕하세요, ${parent}!\n${academy} 상담실입니다.\n\n오늘 바쁘신 중에도 ${student} 학생의 ${course} 교육 상담을 위해 시간 내어주셔서 진심으로 감사드립니다.\n\n상담 중 문의주신 상세 커리큘럼 및 개설 시간표를 확인 후 안내해 드립니다. 추가적인 질문이 있으시거나 무료 체험수업을 원하실 경우 편하게 답장 또는 전화 주시면 친절히 안내해 드리겠습니다.\n\n- ${academy} 상담실 드림`;
  }

  return `${subject}\n\n${body}`;
}

// 1. Health check
app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    timestamp: new Date().toISOString(),
    aiConfigured: Boolean(process.env.GEMINI_API_KEY),
    models: FALLBACK_MODELS,
  });
});

// 2. AI Consultation Analysis Endpoint
app.post('/api/analyze-consultation', async (req, res) => {
  const { type, content, audioBase64, mimeType } = req.body;

  if (!type) {
    return res.status(400).json({ success: false, error: '분석 요청 유형(type)이 필요합니다.' });
  }

  const systemInstruction = `당신은 '아이디어큐브코딩학원'의 전문 AI 상담 분석 비서입니다.
학부모와의 전화 상담 음성 또는 상담 텍스트/녹취록을 분석하여 다음 규격에 맞는 정확하고 구조화된 JSON 데이터만 추출하세요.

[분석 원칙 - 엄격 준수]
1. 상담 내용에서 명확하게 확인되는 정보만 추출합니다.
2. 대화에 없는 정보는 절대 임의로 지어내지(환각) 않습니다.
3. 학생 이름과 보호자(학부모) 이름을 철저히 구분합니다.
4. 학년은 임의로 추측하지 않고 다음과 같이 표준화합니다:
   - 초1 ~ 초6
   - 중1 ~ 중3
   - 고1 ~ 고3
   - 예: '초등학교 5학년' -> '초5', '중학교 1학년' -> '중1'
5. 전화번호가 명시되지 않았다면 추측하지 않고 '미상'으로 기재합니다.
6. 학생의 코딩 수준이나 역량을 AI가 임의로 평가하지 않고, 상담에서 언급된 사실(예: '엔트리 6개월 배움', '파이썬 기초 문법 수강')만 기술합니다.
7. 반복되는 인사말, 추임새는 요약에서 제외합니다.
8. 학부모의 문의사항과 학원의 답변/안내를 명확히 구분하여 summary에 2~3문장으로 간결하고 전문적으로 요약합니다.
9. 정보가 없거나 불명확한 필드는 반드시 '미상'으로 기록합니다.
10. follow_up에는 상담 후 학원 담당자가 취해야 할 구체적인 후속 조치(예: '시간표 확인 후 내일 오전 재통화', '체험수업 토요일 2시 예약 안내문자 발송')를 제안합니다.`;

  let parts: any[] = [];

  if (type === 'audio') {
    if (!audioBase64 || !mimeType) {
      return res.status(400).json({ success: false, error: '오디오 데이터(audioBase64, mimeType)가 필요합니다.' });
    }
    parts.push({
      inlineData: {
        mimeType: mimeType,
        data: audioBase64,
      },
    });
    parts.push({
      text: '위의 학부모 전화 상담 음성을 듣고 한국어로 정확하게 내용을 파악하여 구조화된 JSON 형식으로 분석 결과를 추출해주세요.',
    });
  } else {
    if (!content || typeof content !== 'string') {
      return res.status(400).json({ success: false, error: '상담 텍스트 내용(content)이 필요합니다.' });
    }
    parts.push({
      text: `다음은 아이디어큐브코딩학원의 학부모 전화 상담 텍스트(녹취록/메모)입니다:\n\n${content}\n\n위 상담 내용을 철저히 분석하여 JSON 형식으로 추출해주세요.`,
    });
  }

  const responseSchema = {
    type: Type.OBJECT,
    properties: {
      student_name: { type: Type.STRING, description: '학생 이름 또는 미상' },
      grade: { type: Type.STRING, description: '학생 학년 (초1~초6, 중1~중3, 고1~고3 또는 미상)' },
      parent_name: { type: Type.STRING, description: '보호자 이름 또는 미상' },
      phone: { type: Type.STRING, description: '연락처 또는 미상' },
      interest_course: { type: Type.STRING, description: '관심 수업/분야 (예: 파이썬, 엔트리, C++, 인공지능 등)' },
      current_level: { type: Type.STRING, description: '현재 코딩 경험 또는 수준 또는 미상' },
      inquiry: { type: Type.STRING, description: '학부모의 핵심 문의 사항' },
      preferred_schedule: { type: Type.STRING, description: '희망 수업 요일 및 시간대 또는 미상' },
      summary: { type: Type.STRING, description: '상담 핵심 내용 2~3문장 요약' },
      follow_up: { type: Type.STRING, description: '상담 후 필요한 구체적 행동/후속조치' },
    },
    required: [
      'student_name',
      'grade',
      'parent_name',
      'phone',
      'interest_course',
      'current_level',
      'inquiry',
      'preferred_schedule',
      'summary',
      'follow_up',
    ],
  };

  try {
    const { response, modelUsed } = await generateWithRetryAndFallback({
      contents: { parts },
      config: {
        systemInstruction,
        temperature: 0.1,
        responseMimeType: 'application/json',
        responseSchema,
      },
    });

    const responseText = response.text || '{}';
    let parsedData;
    try {
      parsedData = JSON.parse(responseText);
    } catch (parseErr) {
      const jsonMatch = responseText.match(/\{[\s\S]*\}/);
      if (jsonMatch) {
        parsedData = JSON.parse(jsonMatch[0]);
      } else {
        throw new Error('AI 응답을 JSON으로 변환할 수 없습니다.');
      }
    }

    return res.json({
      success: true,
      data: parsedData,
      modelUsed,
      rawResponse: responseText,
    });
  } catch (error: any) {
    console.error('AI Consultation Analysis Error after retries/fallback:', error);

    // If text analysis was requested, execute smart fallback parser so user workflow is never blocked
    if (type === 'text' && content) {
      console.log('[Safe Fallback] Applying heuristic consultation fallback parser...');
      const fallbackData = heuristicConsultationFallback(content);
      return res.json({
        success: true,
        data: fallbackData,
        isFallback: true,
        warning: 'AI 서비스 트래픽 급증(503)으로 인해 로컬 스마트 복구 모드로 분석되었습니다. 상담자 검토 화면에서 내용을 확인해주세요.',
      });
    }

    return res.status(503).json({
      success: false,
      error: 'AI 분석 서버의 일시적인 부하(503)로 처리가 지연되었습니다. 잠시 후 다시 시도해주세요.',
      details: error.message,
    });
  }
});

// 3. AI Marketing / Follow-Up Message Generator
app.post('/api/generate-message', async (req, res) => {
  const { studentName, parentName, grade, interestCourse, status, summary, academyName, targetTone } = req.body;

  const prompt = `당신은 코딩 전문 학원 '${academyName || '아이디어큐브코딩학원'}'의 친절하고 전문적인 상담 실장입니다.
다음 학생 및 상담 정보를 바탕으로 학부모님께 발송할 정중하고 매력적인 맞춤형 문자/카카오톡 알림톡 메시지를 작성해주세요.

[상담 정보]
- 학생명: ${studentName || '학생'}
- 학부모명: ${parentName || '학부모님'}
- 학년: ${grade || '미상'}
- 관심 수업: ${interestCourse || '코딩 과정'}
- 현재 상담 상태: ${status || '신규상담'}
- 상담 요약: ${summary || '코딩 수업 문의'}
- 메시지 톤앤매너: ${targetTone || '정중하고 신뢰감 있는 친절한 어조'}

[상황별 안내 방향]
- 신규상담/재상담: 상담 감사 인사, 학생 맞춤 커리큘럼 간략 소개, 시간표 확인 안내
- 체험예정: 무료 1:1 진단 및 체험수업 일시 안내, 준비물 및 학원 위치 안내
- 보류/재홍보: 계절 방학 특강 또는 학생 연령에 맞춘 신규 개설반 안내, 부담 없는 상담 환영
- 등록: 아이디어큐브코딩학원 입학 환영 인사, 첫 수업 준비 안내 및 성장에 대한 약속

[작성 규칙]
1. 불필요한 서두(예: "네, 작성해드리겠습니다") 없이 [메시지 제목]과 [본문 내용]으로 구성된 완성된 문자 텍스트만 출력하세요.
2. 학원 대표번호, 학원 위치, 담당자 문의 문구를 하단에 자연스럽게 포함하세요.
3. 길이는 스마트폰에서 한눈에 읽기 좋은 300~500자 내외로 작성하세요.`;

  try {
    const { response, modelUsed } = await generateWithRetryAndFallback({
      contents: prompt,
      config: {
        temperature: 0.7,
      },
    });

    return res.json({
      success: true,
      message: response.text?.trim() || '',
      modelUsed,
    });
  } catch (error: any) {
    console.error('Generate Message Error, using safe template fallback:', error);
    // Safe template fallback so user never gets stuck with an error dialog
    const fallbackText = generateFallbackMessage({
      studentName,
      parentName,
      grade,
      interestCourse,
      status,
      academyName,
    });

    return res.json({
      success: true,
      message: fallbackText,
      isFallback: true,
      warning: 'AI 서버 지연으로 고품질 맞춤 템플릿으로 생성되었습니다.',
    });
  }
});

// 4. Google Sheets Sync Proxy
app.post('/api/sync-sheets', async (req, res) => {
  try {
    const { webhookUrl, record } = req.body;
    if (webhookUrl && webhookUrl.startsWith('http')) {
      try {
        const response = await fetch(webhookUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(record),
        });
        if (!response.ok) {
          throw new Error(`웹훅 서버 응답 오류 (${response.status})`);
        }
        return res.json({ success: true, message: 'Google Sheets 웹훅 전송 완료' });
      } catch (err: any) {
        return res.json({ success: false, error: err.message });
      }
    }
    return res.json({ success: true, message: '스프레드시트 포맷 데이터 생성 완료 (로컬 동기화)' });
  } catch (error: any) {
    return res.status(500).json({ success: false, error: error.message });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`아이디어큐브코딩학원 AI 상담관리 서버 가동: http://localhost:${PORT}`);
  });
}

startServer();

