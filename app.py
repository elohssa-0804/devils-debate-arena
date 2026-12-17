import json
import os
from typing import List, Optional

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from prompts import (
    FINAL_REPORT_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    PERSONAS,
    build_boss_system_prompt,
)

load_dotenv()

app = Flask(__name__)

# 可透過環境變數切換模型，預設使用免費額度穩定且速度快的 gemini-2.5-flash
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_ROUNDS = 3


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("未設定 GEMINI_API_KEY 環境變數，請先確認設定。")
    return genai.Client(api_key=api_key)


# ---------- Pydantic Structured Output Schemas ----------

class BossAttackSchema(BaseModel):
    attack_move: str = Field(description="4到8字的犀利招式名稱，例如：獲客成本穿刺、因果倒置檢核")
    targeted_weakness: str = Field(description="一句話總結本回合鎖定的核心漏洞")
    message: str = Field(description="對手的完整質詢內容，100到170字，結尾包含尖銳提問")


class JudgeTurnSchema(BaseModel):
    logic_score: int = Field(ge=0, le=100, description="邏輯嚴密性 0-100")
    evidence_score: int = Field(ge=0, le=100, description="證據與具體度 0-100")
    relevance_score: int = Field(ge=0, le=100, description="切題與回應度 0-100")
    fallacy_detected: str = Field(description="偵測到的邏輯謬誤或答辯盲點；若無則填「無明顯邏輯謬誤」")
    ruling_comment: str = Field(description="裁判的客觀判詞，40到80字")


class RadarScoresSchema(BaseModel):
    logic: int = Field(ge=0, le=100, description="邏輯嚴密")
    evidence: int = Field(ge=0, le=100, description="證據具體")
    relevance: int = Field(ge=0, le=100, description="回應切題")
    composure: int = Field(ge=0, le=100, description="抗壓穩健")
    persuasion: int = Field(ge=0, le=100, description="整體說服力")


class FinalReportSchema(BaseModel):
    verdict_title: str = Field(description="簡短結案評語標題，例如：防線穩固：成功頂住壓力測試")
    summary: str = Field(description="一句話總結整場攻防表現")
    radar: RadarScoresSchema
    strengths: List[str] = Field(description="2到3點防守亮點")
    blindspots: List[str] = Field(description="2到3點暴露出的致命盲點")
    actionable_upgrades: List[str] = Field(description="2到3條可直接落地的論點強化建議")


# ---------- Helper Functions ----------

def call_structured_llm(system_prompt: str, user_content: str, schema, temperature: float):
    client = get_client()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_content,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )
    return json.loads(response.text)


def calculate_damage(logic: int, evidence: int, relevance: int):
    """確定性傷害公式：避免由 LLM 隨意生成失衡血量"""
    avg_score = round((logic + evidence + relevance) / 3)
    boss_dmg = max(5, int((avg_score - 35) * 0.65)) if avg_score >= 45 else 0
    player_dmg = max(0, int((85 - avg_score) * 0.55))
    return avg_score, boss_dmg, player_dmg


def format_history(history: list) -> str:
    lines = []
    for item in history:
        role_label = "【魔鬼對手】" if item["role"] == "boss" else "【防守方】"
        lines.append(f"{role_label}：{item['content']}")
    return "\n".join(lines)


# ---------- Routes ----------

@app.route("/")
def index():
    return render_template("index.html", personas=list(PERSONAS.values()))


@app.route("/api/start", methods=["POST"])
def start_debate():
    try:
        data = request.get_json(force=True)
        thesis = (data.get("thesis") or "").strip()
        persona_id = data.get("persona_id", "vc")

        if len(thesis) < 10:
            return jsonify({"error": "請輸入至少 10 個字的完整主張或提案，對手才找得到破綻！"}), 400
        if persona_id not in PERSONAS:
            return jsonify({"error": "無效的對手角色。"}), 400

        prompt = (
            f"防守方提出的原始主張如下：\n「{thesis}」\n\n"
            "現在是第 1 回合（開場突襲）。請立刻找出這個主張最致命的漏洞並發動第一波質詢。"
        )
        attack = call_structured_llm(
            system_prompt=build_boss_system_prompt(persona_id),
            user_content=prompt,
            schema=BossAttackSchema,
            temperature=0.85,
        )
        return jsonify({"round": 1, "attack": attack})
    except Exception as e:
        return jsonify({"error": f"啟動辯論失敗：{str(e)}"}), 500


@app.route("/api/turn", methods=["POST"])
def debate_turn():
    try:
        data = request.get_json(force=True)
        thesis = (data.get("thesis") or "").strip()
        persona_id = data.get("persona_id", "vc")
        current_round = int(data.get("round", 1))
        history = data.get("history", [])
        user_defense = (data.get("user_defense") or "").strip()
        player_hp = int(data.get("player_hp", 100))
        boss_hp = int(data.get("boss_hp", 100))

        if len(user_defense) < 5:
            return jsonify({"error": "防守回應太短了（至少 5 個字），這樣會直接被對手秒殺！"}), 400

        last_boss_msg = next(
            (item["content"] for item in reversed(history) if item["role"] == "boss"),
            "",
        )

        # 1) 呼叫 Agent B（冷酷裁判）進行本回合客觀評分
        judge_prompt = f"""原始主張：{thesis}

本回合（第 {current_round} 回合）魔鬼對手的質詢：
{last_boss_msg}

防守方（使用者）的回應：
{user_defense}

請嚴格依評分紀律給分並撰寫判詞。"""

        judge_result = call_structured_llm(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_content=judge_prompt,
            schema=JudgeTurnSchema,
            temperature=0.2,
        )

        # 2) Python 確定性公式換算血量
        avg_score, boss_dmg, player_dmg = calculate_damage(
            judge_result["logic_score"],
            judge_result["evidence_score"],
            judge_result["relevance_score"],
        )
        new_boss_hp = max(0, boss_hp - boss_dmg)
        new_player_hp = max(0, player_hp - player_dmg)

        judge_payload = {
            **judge_result,
            "avg_score": avg_score,
            "boss_dmg": boss_dmg,
            "player_dmg": player_dmg,
        }

        updated_history = history + [{"role": "user", "content": user_defense}]
        game_over = (
            current_round >= MAX_ROUNDS or new_player_hp <= 0 or new_boss_hp <= 0
        )

        next_attack: Optional[dict] = None
        final_report: Optional[dict] = None
        winner: Optional[str] = None

        if not game_over:
            # 3A) 呼叫 Agent A（魔鬼對手）發動下一回合追擊
            next_round = current_round + 1
            boss_prompt = f"""原始主張：{thesis}

目前已進行的攻防紀錄：
{format_history(updated_history)}

裁判剛才對防守方上一輪回應的評語參考：{judge_result['ruling_comment']}（平均 {avg_score} 分）

現在進入第 {next_round} / {MAX_ROUNDS} 回合。請針對防守方剛剛的回應發動更深層的反擊與追問！"""

            next_attack = call_structured_llm(
                system_prompt=build_boss_system_prompt(persona_id),
                user_content=boss_prompt,
                schema=BossAttackSchema,
                temperature=0.85,
            )
        else:
            # 3B) 勝負判定 + 呼叫 Agent B 產出最終論點健檢報告
            if new_player_hp <= 0 and new_boss_hp <= 0:
                winner = "draw"
            elif new_boss_hp <= 0 or new_player_hp > new_boss_hp:
                winner = "player"
            elif new_player_hp <= 0 or new_boss_hp > new_player_hp:
                winner = "boss"
            else:
                winner = "draw"

            report_prompt = f"""原始主張：{thesis}
挑戰對手：{PERSONAS.get(persona_id, PERSONAS['vc'])['name']}
最終血量：防守方 {new_player_hp} HP vs 對手 {new_boss_hp} HP

完整攻防紀錄：
{format_history(updated_history)}

請產出最終的論點健檢報告。"""

            final_report = call_structured_llm(
                system_prompt=FINAL_REPORT_SYSTEM_PROMPT,
                user_content=report_prompt,
                schema=FinalReportSchema,
                temperature=0.3,
            )

        return jsonify(
            {
                "round": current_round,
                "next_round": current_round + 1 if not game_over else current_round,
                "judge": judge_payload,
                "player_hp": new_player_hp,
                "boss_hp": new_boss_hp,
                "game_over": game_over,
                "winner": winner,
                "next_attack": next_attack,
                "final_report": final_report,
            }
        )
    except Exception as e:
        return jsonify({"error": f"回合運算失敗：{str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
