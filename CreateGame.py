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
    turn_count: int
) -> Dict[str, Any]:
    """
    연속 스토리 콘텐츠 생성
    
    턴 수에 따라 엔딩 여부를 결정하고, 자연스러운 스토리 흐름 생성
    """
    keywords_text = ", ".join(keywords)
    
    # 엔딩 조건: 3~5턴 후 자연스럽게 종료
    should_end = turn_count >= 4 or (turn_count >= 3 and random.random() > 0.5)
    
    if should_end:
        # 엔딩 생성
        prompt = f"""당신은 해양 안전 교육 스토리 게임의 작가입니다.

이전 스토리:
{story_context if story_context else "첫 번째 장면입니다."}

현재 상황: {player_count}명의 여행객이 {keywords_text}에서 {activity}을(를) 하고 있습니다.

이제 스토리의 **자연스러운 엔딩**을 만들어주세요.

다음 JSON 형식으로 정확히 응답해주세요 (다른 텍스트 없이 JSON만):
{{
    "weather": "현재 날씨",
    "event": "마무리되는 상황 (긍정적인 결말)",
    "description": "스토리의 마무리 장면을 3-4문장으로 묘사. 여행객들이 안전하게 하루를 마무리하는 모습",
    "ending_message": "해양 안전 교육의 핵심 메시지를 담은 엔딩 문구 (2-3문장)"
}}

참고: 엔딩은 긍정적이고 교훈적이어야 합니다. 여행객들이 안전하게 즐거운 시간을 보냈다는 느낌으로 마무리해주세요."""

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
    
    # 폴백
    if should_end:
        return {
            "weather": "맑은 하늘",
            "event": "즐거운 하루가 마무리되고 있다",
            "description": f"{player_count}명의 여행객이 안전하게 하루를 마무리했습니다. 해양 안전 수칙을 잘 지키며 즐거운 시간을 보냈습니다.",
            "ending_message": "바다는 아름답지만 항상 안전이 먼저입니다. 오늘 배운 해양 안전 수칙을 기억하세요!",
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
# 이미지 생성
# ============================================================================

async def generate_image(activity: str, keywords: List[str], weather: str, event: str) -> str:
    """Mock 이미지 URL 생성"""
    prompt_hash = hashlib.md5(f"{activity}{weather}{event}".encode()).hexdigest()[:12]
    return f"https://picsum.photos/seed/{prompt_hash}/1024/576"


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
    
    # Gemini로 스토리 생성
    content = await generate_story_content(
        player_count=request.playerCount,
        activity=request.activity,
        keywords=request.keywords,
        story_context=story_context,
        turn_count=turn_count
    )
    
    is_ending = content.get('is_ending', False)
    
    # 이미지 생성
    image_url = await generate_image(
        request.activity,
        request.keywords,
        content['weather'],
        content['event']
    )
    
    # 상황 구성
    situation = Situation(
        weather=content['weather'],
        event=content['event'],
        description=content['description']
    )
    
    # 스토리 맥락 업데이트
    new_context = f"{story_context}\n\n[턴 {turn_count}] {content['event']}: {content['description']}"
    
    # 선택지 구성 (엔딩이 아닐 때만)
    options = []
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
        random.shuffle(options)
        for i, opt in enumerate(options):
            opt.id = i + 1
    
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


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "3.0.0", "ai_provider": "gemini"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
