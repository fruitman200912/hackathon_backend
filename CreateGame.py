"""
CreateGame API - 연속 스토리 게임 엔드포인트 (Gemini AI 통합)
==================================================================
스토리가 계속 이어지는 인터랙티브 해양 안전 교육 게임
"""

import hashlib
import json
import random
import uuid
import re
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ============================================================================
# Gemini API 설정
# ============================================================================

GEMINI_API_KEY = "AIzaSyCLclnViKE_VUKhQ2fXKugB3nNCky2Yyyo"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

# ============================================================================
# FastAPI 앱 초기화
# ============================================================================

app = FastAPI(
    title="Interactive Story Game API",
    description="연속 스토리 해양 안전 교육 게임 API (Gemini AI 통합)",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Pydantic 모델 정의
# ============================================================================

class GameRequest(BaseModel):
    """게임 시작/계속 요청"""
    playerCount: int = Field(..., ge=1, le=10, description="참여 인원수")
    activity: str = Field(..., description="현재/선택한 활동")
    keywords: List[str] = Field(..., description="상황 키워드")
    storyContext: Optional[str] = Field(None, description="이전 스토리 맥락 (연속 진행용)")
    turnCount: Optional[int] = Field(1, description="현재 턴 수")
    correctCount: Optional[int] = Field(0, description="올바른 선택 횟수")
    wrongCount: Optional[int] = Field(0, description="잘못된 선택 횟수")


class Situation(BaseModel):
    """현재 상황 정보"""
    weather: str = Field(..., description="날씨 상태")
    event: str = Field(..., description="현재 상황/이벤트")
    description: str = Field(..., description="상황에 대한 상세 설명")


class Option(BaseModel):
    """다음 선택지"""
    id: int = Field(..., description="선택지 ID")
    text: str = Field(..., description="선택지 텍스트")
    isCorrect: bool = Field(..., description="안전한 선택인지 여부")
    nextActivity: str = Field(..., description="이 선택 후 이어질 활동")


class GameResponse(BaseModel):
    """게임 응답"""
    pageId: str = Field(..., description="고유 페이지 ID")
    situation: Situation = Field(..., description="현재 상황 정보")
    imageUrl: str = Field(..., description="생성된 배경 이미지 URL")
    nextOptions: List[Option] = Field(..., description="다음 선택지 목록")
    turnCount: int = Field(..., description="현재 턴 수")
    isEnding: bool = Field(..., description="엔딩인지 여부")
    endingMessage: Optional[str] = Field(None, description="엔딩 메시지")
    storyContext: str = Field(..., description="누적 스토리 맥락")
    isCached: bool = Field(..., description="캐시 히트 여부")


# ============================================================================
# Gemini API 통합 레이어
# ============================================================================

async def call_gemini_api(prompt: str) -> str:
    """Gemini API를 호출하여 텍스트 생성"""
    import httpx
    
    url = f"{GEMINI_API_URL}?key={GEMINI_API_KEY}"
    
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.9,
            "topK": 40,
            "topP": 0.95,
            "maxOutputTokens": 2048,
        }
    }
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(url, json=payload)
            
            if response.status_code == 200:
                result = response.json()
                text = result['candidates'][0]['content']['parts'][0]['text']
                return text.strip()
            else:
                print(f"⚠️ Gemini API 오류: {response.status_code}")
                return None
                
    except Exception as e:
        print(f"⚠️ Gemini API 호출 실패: {e}")
        return None


async def generate_story_content(
    player_count: int,
    activity: str,
    keywords: List[str],
    story_context: str,
    turn_count: int,
    correct_count: int = 0,
    wrong_count: int = 0
) -> Dict[str, Any]:
    """
    연속 스토리 콘텐츠 생성

    턴 수에 따라 엔딩 여부를 결정하고, 선택 결과에 따른 자연스러운 스토리 흐름 생성
    """
    keywords_text = ", ".join(keywords)
    total_choices = correct_count + wrong_count

    # 엔딩 조건: 3~5턴 후 자연스럽게 종료
    should_end = turn_count >= 4 or (turn_count >= 3 and random.random() > 0.5)

    # 엔딩 타입 결정: 선택 결과에 따라
    if total_choices > 0:
        safety_rate = correct_count / total_choices
        if safety_rate >= 0.8:
            ending_type = "good"  # 대부분 안전한 선택
            ending_mood = "행복하고 안전한"
        elif safety_rate >= 0.5:
            ending_type = "neutral"  # 반반
            ending_mood = "다행히 무사하지만 아슬아슬했던"
        else:
            ending_type = "bad"  # 위험한 선택이 많음
            ending_mood = "위험했던 상황을 겨우 모면한"
    else:
        ending_type = "good"
        ending_mood = "평화로운"

    if should_end:
        # 엔딩 생성 - 선택 결과 반영
        prompt = f"""당신은 해양 안전 교육 스토리 게임의 작가입니다.

이전 스토리:
{story_context if story_context else "첫 번째 장면입니다."}

현재 상황: {player_count}명의 여행객이 {keywords_text}에서 {activity}을(를) 하고 있습니다.

**플레이어 선택 기록:**
- 안전한 선택: {correct_count}회
- 위험한 선택: {wrong_count}회
- 엔딩 분위기: {ending_mood}

이제 스토리의 **자연스러운 엔딩**을 만들어주세요. 플레이어의 선택에 따른 결과를 반영해야 합니다.

다음 JSON 형식으로 정확히 응답해주세요 (다른 텍스트 없이 JSON만):
{{
    "weather": "현재 날씨 (엔딩 분위기에 맞게)",
    "event": "마무리되는 상황 (선택 결과에 맞는 결말)",
    "description": "스토리의 마무리 장면을 3-4문장으로 묘사. 플레이어의 선택 결과가 자연스럽게 반영되어야 함",
    "ending_message": "해양 안전 교육의 핵심 메시지를 담은 엔딩 문구 (2-3문장). 위험한 선택이 많았다면 경각심을, 안전한 선택이 많았다면 칭찬을"
}}

중요:
- 위험한 선택이 많았다면({wrong_count}회): 부상, 위기 상황, 구조대 출동 등 긴장감 있는 결말
- 안전한 선택이 많았다면({correct_count}회): 즐겁고 무사한 하루, 뿌듯한 마무리
- 반반이라면: 아슬아슬했지만 다행히 무사한 결말"""

    else:
        # 다음 스토리 장면 생성
        prompt = f"""당신은 해양 안전 교육 스토리 게임의 작가입니다.

이전 스토리:
{story_context if story_context else "첫 번째 장면입니다."}

현재 상황: {player_count}명의 여행객이 {keywords_text}에서 {activity}을(를) 하고 있습니다.
현재 턴: {turn_count}턴

다음 JSON 형식으로 새로운 장면을 만들어주세요 (다른 텍스트 없이 JSON만):
{{
    "weather": "현재 날씨 상태",
    "event": "{activity} 중 발생하는 해양 안전 관련 상황",
    "description": "현재 상황을 몰입감 있게 2-3문장으로 묘사",
    "option1_text": "안전한 대응 방법 (올바른 선택)",
    "option1_next": "이 선택 후 이어질 다음 활동",
    "option2_text": "위험하거나 부적절한 대응 (잘못된 선택)", 
    "option2_next": "이 선택 후 이어질 다음 활동"
}}

중요 규칙:
1. 상황은 이전 스토리와 자연스럽게 연결되어야 합니다
2. 각 선택지의 결과로 이어지는 "다음 활동"은 구체적이어야 합니다
3. 예시 다음 활동: "해변으로 이동", "스노클링 계속하기", "휴식 취하기", "안전요원에게 가기" 등
4. 해양 안전 교육적 가치가 있어야 합니다"""

    response_text = await call_gemini_api(prompt)
    
    if response_text:
        try:
            clean_text = response_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            if clean_text.startswith("```"):
                clean_text = clean_text[3:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
            clean_text = clean_text.strip()
            
            content = json.loads(clean_text)
            content['is_ending'] = should_end
            return content
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON 파싱 실패: {e}")
    
    # 폴백 - 선택 결과에 따른 엔딩
    if should_end:
        if ending_type == "good":
            return {
                "weather": "맑은 하늘",
                "event": "즐거운 하루가 마무리되고 있다",
                "description": f"{player_count}명의 여행객이 안전하게 하루를 마무리했습니다. 해양 안전 수칙을 잘 지키며 즐거운 시간을 보냈습니다.",
                "ending_message": "훌륭합니다! 안전한 선택들 덕분에 즐거운 하루를 보낼 수 있었어요. 앞으로도 해양 안전 수칙을 기억하세요!",
                "is_ending": True
            }
        elif ending_type == "neutral":
            return {
                "weather": "구름이 걷히는 하늘",
                "event": "아슬아슬했지만 무사히 하루를 마쳤다",
                "description": f"{player_count}명의 여행객이 몇 번의 위험한 순간이 있었지만 다행히 무사했습니다. 조금 더 조심했다면 더 좋았을 거예요.",
                "ending_message": "다행히 무사했지만 위험한 순간도 있었네요. 바다에서는 항상 안전이 먼저라는 걸 기억하세요!",
                "is_ending": True
            }
        else:
            return {
                "weather": "흐린 하늘",
                "event": "위험한 상황을 겨우 모면했다",
                "description": f"{player_count}명의 여행객이 여러 위험한 상황에 처했습니다. 다행히 구조대의 도움으로 큰 사고는 피했지만 아찔한 하루였습니다.",
                "ending_message": "오늘은 운이 좋았지만, 위험한 선택들이 많았어요. 바다는 아름답지만 방심하면 큰 사고로 이어질 수 있습니다. 안전 수칙을 꼭 지켜주세요!",
                "is_ending": True
            }
    else:
        return {
            "weather": "맑은 날씨",
            "event": f"{activity} 중 상황 발생",
            "description": f"{player_count}명의 여행객이 {keywords_text}에서 {activity}을(를) 즐기고 있다.",
            "option1_text": "안전하게 대응한다",
            "option1_next": "안전한 곳으로 이동",
            "option2_text": "무리하게 행동한다",
            "option2_next": "위험한 상황 지속",
            "is_ending": False
        }


# ============================================================================
# 이미지 생성 (Gemini AI 동적 프롬프트 + Pollinations.ai)
# ============================================================================

async def generate_image_prompt_with_ai(
    activity: str,
    weather: str,
    event: str,
    description: str,
    options: List[str] = None,
    is_ending: bool = False
) -> str:
    """
    Gemini AI를 사용해 한국어 상황을 영어 이미지 프롬프트로 동적 변환
    하드코딩 없이 완전히 동적으로 생성
    """
    options_text = ""
    if options and len(options) > 0:
        options_text = f"선택지: {', '.join(options)}"
    
    prompt_request = f"""다음 한국어 게임 상황을 영어 이미지 생성 프롬프트로 변환해주세요.

상황 정보:
- 활동: {activity}
- 날씨: {weather}
- 이벤트: {event}
- 설명: {description}
{f'- {options_text}' if options_text else ''}
- 엔딩 여부: {'예 (평화로운 마무리 장면)' if is_ending else '아니오'}

요구사항:
1. 영어로만 작성
2. 해양/해변 배경의 일러스트레이션 스타일
3. 40단어 이내로 간결하게
4. 단순히 쉼표로 구분된 키워드 나열 (문장 아님)
5. "digital illustration, anime style" 로 시작
6. 위험한 상황이면 dramatic atmosphere 포함
7. 평화로운 상황이면 serene peaceful 포함

프롬프트만 출력하세요 (다른 설명 없이):"""

    result = await call_gemini_api(prompt_request)
    
    if result:
        # 결과 정리
        prompt = result.strip().strip('"').strip("'")
        # 기본 품질 태그 추가
        if "digital" not in prompt.lower():
            prompt = "digital illustration, anime style, " + prompt
        prompt += ", high quality, vibrant colors, 16:9"
        return prompt
    
    # Gemini 실패시 기본 프롬프트 생성
    base = "digital illustration, anime style, ocean beach scene"
    if is_ending:
        return f"{base}, peaceful sunset, happy ending, golden hour, calm waters, high quality"
    elif "위험" in event or "폭풍" in event or "상어" in event:
        return f"{base}, dramatic atmosphere, stormy ocean, warning, tension, high quality"
    else:
        return f"{base}, {activity}, {weather}, sunny tropical water, high quality"


async def generate_image(
    activity: str,
    keywords: List[str],
    weather: str,
    event: str,
    is_ending: bool = False,
    description: str = "",
    options: List[str] = None
) -> str:
    """
    Pollinations.ai를 사용한 동적 AI 이미지 생성
    Gemini로 동적 프롬프트 생성 후 이미지 URL 반환
    """
    # Gemini AI로 동적 프롬프트 생성
    prompt = await generate_image_prompt_with_ai(
        activity=activity,
        weather=weather,
        event=event,
        description=description,
        options=options,
        is_ending=is_ending
    )
    
    # 프롬프트 길이 제한 (URL 길이 제한 방지)
    if len(prompt) > 500:
        prompt = prompt[:500]

    # URL 인코딩 - 안전한 문자 유지
    import urllib.parse
    encoded_prompt = urllib.parse.quote(prompt, safe=',')

    # Pollinations.ai API URL
    random_seed = random.randint(1, 999999)
    image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1024&height=576&seed={random_seed}&nologo=true"

    print(f"🖼️ AI 이미지 프롬프트: {prompt[:80]}...")
    print(f"🔗 이미지 URL 길이: {len(image_url)}")

    return image_url


# ============================================================================
# API 엔드포인트
# ============================================================================

@app.post("/api/game/create", response_model=GameResponse)
async def create_game(request: GameRequest) -> GameResponse:
    """
    연속 스토리 게임 API
    
    각 턴마다 새로운 상황과 선택지를 생성하고,
    3~5턴 후 자연스럽게 엔딩으로 마무리합니다.
    """
    
    turn_count = request.turnCount or 1
    story_context = request.storyContext or ""
    correct_count = request.correctCount or 0
    wrong_count = request.wrongCount or 0

    # Gemini로 스토리 생성 - 선택 기록 전달
    content = await generate_story_content(
        player_count=request.playerCount,
        activity=request.activity,
        keywords=request.keywords,
        story_context=story_context,
        turn_count=turn_count,
        correct_count=correct_count,
        wrong_count=wrong_count
    )
    
    is_ending = content.get('is_ending', False)
    
    # 상황 구성
    situation = Situation(
        weather=content['weather'],
        event=content['event'],
        description=content['description']
    )
    
    # 선택지 구성 (엔딩이 아닐 때만)
    options = []
    option_texts = []
    if not is_ending:
        opt1 = Option(
            id=1, 
            text=content['option1_text'], 
            isCorrect=True,
            nextActivity=content['option1_next']
        )
        opt2 = Option(
            id=2, 
            text=content['option2_text'], 
            isCorrect=False,
            nextActivity=content['option2_next']
        )
        options = [opt1, opt2]
        option_texts = [content['option1_text'], content['option2_text']]
        random.shuffle(options)
        for i, opt in enumerate(options):
            opt.id = i + 1
    
    # 이미지 생성 (선택지 정보 포함)
    image_url = await generate_image(
        activity=request.activity,
        keywords=request.keywords,
        weather=content['weather'],
        event=content['event'],
        is_ending=is_ending,
        description=content['description'],
        options=option_texts
    )
    
    # 스토리 맥락 업데이트
    new_context = f"{story_context}\n\n[턴 {turn_count}] {content['event']}: {content['description']}"
    
    return GameResponse(
        pageId=str(uuid.uuid4()),
        situation=situation,
        imageUrl=image_url,
        nextOptions=options,
        turnCount=turn_count,
        isEnding=is_ending,
        endingMessage=content.get('ending_message') if is_ending else None,
        storyContext=new_context,
        isCached=False
    )


@app.get("/api/activities")
async def get_activities():
    """동적 활동 목록 반환"""
    activities = [
        "스노클링",
        "해변 수영",
        "카약 타기",
        "보트 투어",
        "해변 산책",
        "서핑",
        "스쿠버 다이빙",
        "낚시",
        "제트스키",
        "패들보드"
    ]
    return {"activities": activities}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "3.0.0", "ai_provider": "gemini"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
