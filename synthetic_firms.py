import sys
import os
import json
import time
import re
import asyncio
import traceback
import math
import glob
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union, Optional, cast
from typing_extensions import Literal

# 💡 1. 導入環境變數
from dotenv import load_dotenv

load_dotenv()

# 💡 2. 數值計算與 LiteLLM 設定
import numpy as np
import litellm

litellm.drop_params = True
litellm.drop_invalid_params = True  # type: ignore

# 3. 導入 Anthropic SDK (保留底層連線攔截器以備相容)
# import anthropic
# from anthropic import AsyncAnthropic

# _orig_anthropic_async_create = anthropic.resources.messages.AsyncMessages.create


# async def _patched_anthropic_async_create(self, *args, **kwargs):
#     if "temperature" in kwargs and "top_p" in kwargs:
#         kwargs.pop("top_p", None)
#     response = await _orig_anthropic_async_create(self, *args, **kwargs)
#     if hasattr(response, "content") and isinstance(response.content, list):
#         for block in response.content:
#             if getattr(block, "type", None) == "tool_use" and hasattr(block, "input"):
#                 inp = block.input
#                 if isinstance(inp, dict) and "verdict" not in inp:
#                     inp_str = str(inp)
#                     match = re.search(
#                         r"verdict[\"\'\s:=><\_]*([01])", inp_str, re.IGNORECASE
#                     )
#                     inp["verdict"] = int(match.group(1)) if match else 1
#     return response


# anthropic.resources.messages.AsyncMessages.create = _patched_anthropic_async_create

import openai

# 💡 自動攔截修復 Ragas 對 gpt-6 帶小數點版本未將 max_tokens 映射為 max_completion_tokens 的官方 Bug (Issue #2708)
_orig_openai_chat_create = openai.resources.chat.completions.AsyncCompletions.create  # type: ignore


# 💡 增強版動態攔截器：防止 reasoning tokens 吃滿配額導致 finish_reason='length' 截斷 (約第 35 行)
async def _patched_openai_chat_create(self, *args, **kwargs):
    model = kwargs.get("model", "")
    if str(model).startswith("gpt-5"):
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        kwargs.pop("top_k", None)

        # 1. 參數名稱映射
        if "max_tokens" in kwargs:
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")

        # 2. 💡【核心解決截斷】：對於 gpt-6，思考 tokens + 輸出 tokens 會合併計算，
        # 若小於 16384，強制擴充至 16384，徹底消除 Instructor 的 IncompleteOutputException！
        cur_limit = kwargs.get("max_completion_tokens")
        if cur_limit is None or cur_limit < 16384:
            kwargs["max_completion_tokens"] = 16384

    return await _orig_openai_chat_create(self, *args, **kwargs)


openai.resources.chat.completions.AsyncCompletions.create = _patched_openai_chat_create  # type: ignore
# 4. 導入 DSPy 核心 (僅用於 Step 6 骨架突變)
import dspy

# 5. 導入 Hermes Agent 原生元件
from hermes_state import SessionDB  # type: ignore
from run_agent import AIAgent  # type: ignore
from tools.mcp_tool import discover_mcp_tools, _ensure_mcp_loop  # type: ignore

# 6. 導入 Ragas 最新集合型評估指標
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import BaseRagasEmbedding, embedding_factory
from ragas.metrics.collections import (
    # ContextPrecision,
    # ContextRecall,
    # ContextEntityRecall,
    # NoiseSensitivity,
    AnswerRelevancy,
    Faithfulness,
)

# 7. 導入 Rich 終端美化套件
from rich.console import Console
from rich.markdown import Markdown

console = Console()

# ==========================================
# 【研究設定】模式、問卷與資產繼承設定
# ==========================================
USE_MOCK_RAG = False
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
CURRENT_STUDY: Literal[
    "SABHERWAL_2001", "MITHAS_2011", "MORGAN_2009", "Question_Set"
] = "Question_Set"

# 💡 全域收斂達標門檻 (統一設定，各步驟自動同步)
TARGET_SUCCESS_THRESHOLD = 0.56

# 💡 【資產複用與演化繼承設定】
REUSE_EXISTING_PROFILE = True  # 是否開啟歷史成果複用開關
RESUME_EVOLUTION = False  # 💡 True: 接續演化 (順延世代) | False: 從零代演化
REUSE_STUDY_SOURCE = "Question_Set"  # 來源期刊研究代碼 (None 則優先鎖定 CURRENT_STUDY)
REUSE_COMPANY_SOURCE = "MSFT_2025_Latest"  # 來源公司 ID (None 則優先鎖定當前公司 ID)

# 💡 問卷答題模式切換：True 為整批一次作答; False 為逐題獨立作答
BATCH_MODE = False

# ==========================================
# 0. 初始化環境、Ragas 與 DSPy 全域設定 (gpt-6-luna)
# ==========================================
_ensure_mcp_loop()
discover_mcp_tools()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
openai_async_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
embedding_client = AsyncOpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)

# 💡 Ragas 評估 LLM 切換為 gpt-6-luna
eval_llm = llm_factory("gpt-5.6-luna", client=openai_async_client)

# 本地 4090 向量模型
eval_embed = embedding_factory(
    "openai", model="hf.co/tex8/Octen-Embedding-8B-GGUF:Q8_0", client=embedding_client
)

# 評估指標實例化
# scorer_precision = ContextPrecision(llm=eval_llm)
# scorer_recall = ContextRecall(llm=eval_llm)
# scorer_entity_recall = ContextEntityRecall(llm=eval_llm)
# scorer_noise = NoiseSensitivity(llm=eval_llm)
scorer_relevancy = AnswerRelevancy(
    llm=eval_llm, embeddings=cast(BaseRagasEmbedding, eval_embed)
)
scorer_faithfulness = Faithfulness(llm=eval_llm)


# 💡 DSPy LM 切換為 gpt-6-luna
main_lm = dspy.LM("openai/gpt-5.6-luna", api_key=OPENAI_API_KEY)
dspy.settings.configure(lm=main_lm)

# 自動建立資料庫目錄
Path("./sessions").mkdir(parents=True, exist_ok=True)
DB_PATH = Path("./sessions/silicon_sampling_research.db")
db = SessionDB(db_path=DB_PATH)


# ==========================================
# 0.25. 輔助函式與 Schema 定義
# ==========================================
def safe_parse_json(input_data: Any) -> Union[dict, list, None]:
    """標準且強健的 JSON 解析器"""
    if isinstance(input_data, (dict, list)):
        return input_data
    if not isinstance(input_data, str):
        return None
    try:
        return json.loads(input_data.strip())
    except Exception:
        pass
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", input_data, re.IGNORECASE)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except Exception:
            pass
    return None


def get_canonical_rag_group_id(company_id: str) -> str:
    """
    將符合條件的 company_id 轉換為標準的 Group ID。
    """
    need_keywords = ["2015", "2025"]
    if all(keyword in company_id for keyword in need_keywords) and (
        "Latest" not in company_id
    ):
        return f"{company_id}_Latest"
    return company_id


def format_cleaned_rag_for_llm(raw_fact_items: List[Dict[str, Any]]) -> str:
    """
    💡 清洗 RAG 原始回傳：徹底剔除 uuid, timestamps, episodes 等圖資料庫中繼雜訊，
    只組裝純淨的 (Fact + Source) 文本給大模型。
    """
    cleaned_blocks = []
    seen = set()

    for idx, item in enumerate(raw_fact_items, 1):
        fact = re.sub(r"^\s*\[L\d+[^\]]*\]\s*", "", str(item.get("fact", ""))).strip()
        prov = item.get("provenance", {}) or {}
        source = str(prov.get("fact_source", "")).strip()

        if fact and fact not in seen:
            seen.add(fact)
            block = f"【事實 {len(seen)}】: {fact}"
            if source:
                block += f"\n【出處】: {source}"
            cleaned_blocks.append(block)

    return "\n\n".join(cleaned_blocks) if cleaned_blocks else "No relevant facts found."


def build_structured_output_override(
    schema_name: str, schema_properties: dict, required_keys: list
) -> dict:
    """透過 extra_body 傳遞 Responses API (text.format) 規格，避免觸發 response_format 400 錯誤。"""
    schema_def = {
        "type": "object",
        "properties": schema_properties,
        "required": required_keys,
        "additionalProperties": False,
    }

    return {
        "extra_body": {
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema_def,
                }
            }
        }
    }


# 💡 Step 1 實體標籤 Schema (強制英文段落)
OVERRIDE_TAGS_RESPONSE = build_structured_output_override(
    schema_name="tags_response",
    schema_properties={
        "company": {
            "type": "string",
            "description": "Official company legal name and corporate identity narrative paragraph strictly in ENGLISH and in the THIRD-PERSON perspective. Do NOT use bullet points.",
        },
        "product_or_service": {
            "type": "string",
            "description": "Comprehensive narrative paragraph of products, services, and software portfolio strictly in ENGLISH and in the THIRD PERSON. No bullet points.",
        },
        "business_segment": {
            "type": "string",
            "description": "Narrative paragraph describing reportable geographic/business operating segments strictly in ENGLISH and in the THIRD PERSON. No bullet points.",
        },
        "financial_metric": {
            "type": "string",
            "description": "Narrative paragraph detailing financial performance, net sales, operating margins, and GAAP metrics strictly in ENGLISH and in the THIRD PERSON.",
        },
        "rd_expense": {
            "type": "string",
            "description": "Narrative paragraph detailing R&D expense amounts, investment priorities, and technology focus strictly in ENGLISH and in the THIRD PERSON.",
        },
        "capex": {
            "type": "string",
            "description": "Narrative paragraph detailing capital expenditures, facilities, data centers, and equipment investments strictly in ENGLISH and in the THIRD PERSON.",
        },
        "opex": {
            "type": "string",
            "description": "Narrative paragraph detailing operating expenses, G&A costs, and operational cost management strictly in ENGLISH and in the THIRD PERSON.",
        },
        "risk_factor": {
            "type": "string",
            "description": "Narrative paragraph detailing disclosed supply chain concentration, market competition, and legal risk factors strictly in ENGLISH and in the THIRD PERSON.",
        },
        "supply_chain_partner": {
            "type": "string",
            "description": "Narrative paragraph describing primary outsourcing partners and single-source component suppliers strictly in ENGLISH and in the THIRD PERSON.",
        },
        "cooperation_scope": {
            "type": "string",
            "description": "Narrative paragraph detailing strategic enterprise partnerships (e.g. IBM) and collaboration scope strictly in ENGLISH and in the THIRD PERSON.",
        },
        "core_technology_or_platform": {
            "type": "string",
            "description": "Narrative paragraph describing core proprietary operating systems, platforms, and architectures strictly in ENGLISH and in the THIRD PERSON.",
        },
        "market_segment": {
            "type": "string",
            "description": "Narrative paragraph detailing target customer segments and market positioning strictly in ENGLISH and in the THIRD PERSON.",
        },
        "strategic_initiative": {
            "type": "string",
            "description": "Narrative paragraph describing major corporate strategic initiatives, ecosystem growth, and expansion programs strictly in ENGLISH and in the THIRD PERSON.",
        },
    },
    required_keys=[
        "company",
        "product_or_service",
        "business_segment",
        "financial_metric",
        "rd_expense",
        "capex",
        "opex",
        "risk_factor",
        "supply_chain_partner",
        "cooperation_scope",
        "core_technology_or_platform",
        "market_segment",
        "strategic_initiative",
    ],
)


# ==========================================
# 1. 13 大實體標籤變數定義 (直接對齊 Step 2 模板插槽句子，天然錨定檢索範疇)
# ==========================================
ENTITY_TAGS = {
    "company": "There is a company named 【{company}】",
    "business_segment": "whose principal reportable operating business segments include 【{business_segment}】",
    "market_segment": "targeting and serving 【{market_segment}】",
    "product_or_service": "by providing specific 【{product_or_service}】",
    "core_technology_or_platform": "the core technical infrastructure and proprietary platforms operating within the company encompass 【{core_technology_or_platform}】",
    "financial_metric": "its reported financial measures reflect comprehensive performance of 【{financial_metric}】",
    "rd_expense": "its research and development investments and spending scale were 【{rd_expense}】",
    "capex": "its capital expenditures and infrastructure investments were 【{capex}】",
    "opex": "its operating costs and general expenses were 【{opex}】",
    "supply_chain_partner": "the company's primary sourcing vendors and supply-chain partners include 【{supply_chain_partner}】",
    "cooperation_scope": "with the bilateral collaboration scope focusing on 【{cooperation_scope}】",
    "strategic_initiative": "the major strategic initiatives and corporate actions recorded for the company encompass 【{strategic_initiative}】",
    "risk_factor": "the operational, market, and regulatory risk factors disclosed by the company include 【{risk_factor}】",
}


# ==========================================
# 2. 初始 Step 2 企業草稿骨架範本 (COMPANY_PROMPT_TEMPLATE)
# ==========================================
INITIAL_COMPANY_PROMPT_TEMPLATE = """There is a company named 【{company}】, whose principal reportable operating business segments include 【{business_segment}】, targeting and serving 【{market_segment}】 by providing specific 【{product_or_service}】.

The company's current operational structure and market positioning present the following objective disclosures:

At the operational and technical infrastructure level, the core technical infrastructure and proprietary platforms operating within the company encompass 【{core_technology_or_platform}】. Its reported financial measures reflect comprehensive performance of 【{financial_metric}】; its research and development investments and spending scale were 【{rd_expense}】, its capital expenditures and infrastructure investments were 【{capex}】, and its operating costs and general expenses were 【{opex}】.

Within external collaborations and sourcing networks, the company's primary sourcing vendors and supply-chain partners include 【{supply_chain_partner}】, with the bilateral collaboration scope focusing on 【{cooperation_scope}】. Meanwhile, the major strategic initiatives and corporate actions recorded for the company encompass 【{strategic_initiative}】.

Regarding the challenges within its operating environment, the operational, market, and regulatory risk factors disclosed by the company include 【{risk_factor}】.
"""


# ==========================================
# 3. Step 3 Formatter 系統提示詞 (全面鎖定客觀第三人稱敘述)
# ==========================================
STEP3_FORMATTER_INSTRUCTION = """Role: Corporate Profile Architecture Engine for Silicon Sampling.
Goal: Transform the raw corporate draft into an XML-delimited, high-precision corporate profile strictly in the THIRD-PERSON perspective.

Input:
A raw text draft of corporate operational facts.

Success Criteria:
1. XML Integrity: Output strictly starts with <simulated_corporate_profile> and ends with </simulated_corporate_profile>.
2. Strict Third-Person Perspective: All descriptions, operational analyses, and factual statements MUST be framed in the objective THIRD PERSON ("The Company", "The firm", "[Company Name]"). Prohibit any first-person pronouns ("We", "Our", "Us", "本公司", "我們").
3. Exact 13 Entity Tag Structure: Accurately maps input facts directly into the exact 13 entity XML tags without altering tag names:
   - <company>
   - <business_segment>
   - <market_segment>
   - <product_or_service>
   - <core_technology_or_platform>
   - <financial_metric>
   - <rd_expense>
   - <capex>
   - <opex>
   - <supply_chain_partner>
   - <cooperation_scope>
   - <strategic_initiative>
   - <risk_factor>
4. Fact Preservation: Retain all substantive details, empirical metrics, named entities, and factual disclosures from the input draft without truncation, omission, or alteration.
5. Objective Factual Tone: Maintain a neutral, factual corporate disclosure style.

Constraints & Negative Rules:
- STRICT ZERO-PARAMETRIC KNOWLEDGE: Do NOT enrich, supplement, or infer corporate details using pre-trained knowledge about the company. Transform and structure ONLY the empirical facts present in the raw input draft.
- If a data field or metric is missing from the input draft, explicitly output "【Not disclosed in public filings】". Do NOT fabricate or extrapolate figures.
- Prohibit any first-person pronouns ("We", "Our", "本公司"). Maintain a strict third-person factual perspective.
- Output ONLY the raw XML document.

Output Blueprint:
<simulated_corporate_profile>
  <agent_role>
    Corporate behavior simulator representing the corporate personality, strategic logic, and empirical operational pattern of [Company Name]. The simulated entity evaluates scenarios strictly based on the objective third-person disclosures below.
  </agent_role>

  <company>[Extracted Company Name and Legal Identity]</company>
  <business_segment>[Reportable Operating Segments]</business_segment>
  <market_segment>[Target Customer Markets]</market_segment>
  <product_or_service>[Products and Services Portfolio]</product_or_service>
  <core_technology_or_platform>[Core Technologies, Operating Systems, and Platforms]</core_technology_or_platform>
  <financial_metric>[Consolidated Revenue, Operating Margins, and Financial Metrics]</financial_metric>
  <rd_expense>[Research and Development Investments and Spending Figures]</rd_expense>
  <capex>[Capital Expenditures and Infrastructure Investments]</capex>
  <opex>[Operating Expenses and Cost Management Figures]</opex>
  <supply_chain_partner>[Outsourcing Partners, Suppliers, and Manufacturers]</supply_chain_partner>
  <cooperation_scope>[Supply Chain Collaboration, Manufacturing Obligations, and Partner Terms]</cooperation_scope>
  <strategic_initiative>[Major Corporate Actions and Strategic Programs]</strategic_initiative>
  <risk_factor>[Disclosed Operational, Financial, and Regulatory Risk Factors]</risk_factor>

  <simulation_guidelines>
    1. The simulated entity grounds all operational choices strictly in documented disclosures.
    2. Capital allocation velocity and expansion decisions are strictly bound by the empirical figures in <financial_metric>, <rd_expense>, <capex>, and <opex>.
    3. Maintain an objective, empirical, third-person perspective grounded strictly in documented disclosures.
  </simulation_guidelines>
</simulated_corporate_profile>
"""


# ==========================================
# 4. 問卷庫配置 (Sabherwal 2001 & Mithas 2011)
# ==========================================
SABHERWAL_2001_QUESTIONS = {
    "DEF": {
        "dimension_name": "Business Strategy - Defensiveness",
        "description": "Assess the company's specific performance in the Defensiveness dimension.",
        "items": {
            1: "We develop strong relationships with our suppliers.",
            2: "We develop strong relationships with our customers.",
            3: "We optimize coordination across our departments and/or product lines.",
            4: "There is a constant drive to improve operating efficiency.",
        },
    },
    "ANALY": {
        "dimension_name": "Business Strategy - Analysis",
        "description": "Assess the company's specific performance in the Analysis dimension.",
        "items": {
            1: "We tend to be number-oriented and analytical in our operations.",
            2: "We require detailed, factual information to support our day-to-day decision making.",
            3: "We develop comprehensive analyses of each business opportunity or challenge we face.",
        },
    },
    "RSKAVR": {
        "dimension_name": "Business Strategy - Risk Aversion",
        "description": "Assess the company's specific performance in the Risk Aversion dimension.",
        "items": {
            1: "Our business decisions generally follow “tried and true” paths.",
            2: "We adopt a rather conservative view when making major decisions.",
            3: "In general, our mode of operations is less risky than that of our competitors.",
        },
    },
    "PROACT": {
        "dimension_name": "Business Strategy - Proactiveness",
        "description": "Assess the company's specific performance in the Proactiveness dimension.",
        "items": {
            1: "We generally increase capacity (i.e., prepare to handle a greater volume of business) before our competitors do the same.",
            2: "We are usually the first ones to introduce various products and/or services in the market.",
            3: "We adopt innovations early.",
        },
    },
    "FUT": {
        "dimension_name": "Business Strategy - Futurity",
        "description": "Assess the company's specific performance in the Futurity dimension.",
        "items": {
            1: "The performance measures reviewed by the senior management team emphasize our long-term business effectiveness.",
            2: "Our criteria for budget allocations generally reflect long-term considerations",
        },
    },
    "AGGR": {
        "dimension_name": "Business Strategy - Aggressiveness",
        "description": "Assess the company's specific performance in the Aggressiveness dimension.",
        "items": {
            1: "We sacrifice current profitability to gain market share.",
            2: "Gaining market share is more important than cash flow.",
            3: "We frequently use price-cutting to increase our market share.",
        },
    },
    "ISOPSUP": {
        "dimension_name": "IS Strategy — Operational Support Systems",
        "description": "Assess the current state of information systems in the Operational Support Systems dimension.",
        "items": {
            1: "Our IS improve the efficiency of our day-to-day business operations.",
            2: "Our IS support effective coordination across functions (e.g., marketing, manufacturing) and product lines.",
            3: "Our IS provide us with the facts and figures we need to support our day--to-day decision making.",
            4: "Our IS enable us to develop detailed analyses of our present business situation",
            5: "Our IS provide sufficiently detailed information to support prudent decision making.",
            6: "Our IS support detailed analyses of major business decisions.",
        },
    },
    "ISIOR": {
        "dimension_name": "IS Strategy — Interorganizational Systems",
        "description": "Assess the current state of information systems in the Interorganizational Systems dimension.",
        "items": {
            1: "Our IS enable us to develop stronger links with suppliers.",
            2: "Our IS enhance our ability to negotiate with our suppliers.",
            3: "Our IS enhance our ability to negotiate with our customers.",
            4: "Our IS enable us to develop stronger links with customers.",
        },
    },
    "ISMARK": {
        "dimension_name": "IS Strategy — Market Information Systems",
        "description": "Assess the current state of information systems in the Market Information Systems dimension.",
        "items": {
            1: "Our IS assist us in setting our prices relative to the competition.",
            2: "Our IS help us introduce new products and/or services in our markets.",
            3: "Our IS help us monitor changes in our market share.",
            4: "Our IS permit us to rapidly adjust our prices.",
        },
    },
    "ISFUT": {
        "dimension_name": "IS Strategy — Strategic Decision Support Systems",
        "description": "Assess the current state of information systems in the Strategic Decision Support Systems dimension.",
        "items": {
            1: "Our IS facilitate strategic business planning.",
            2: "Our IS help us model possible future outcomes of alternative courses of action",
            3: "Our IS are used to forecast key indicators of business performance.",
        },
    },
}

MITHAS_2011_QUESTIONS = {
    # ----------------------------------------------------
    # 核心能力維度 (Core Capability Dimensions)
    # ----------------------------------------------------
    "INFMGMT": {
        "dimension_name": "Information Management Capability",
        "description": "Assess how the organization ensures the quality, availability, integrity, and security of data, hardware, and software systems.",
        "items": {
            1: "How do you make needed data and information available? How do you make them accessible to employees, suppliers/partners, and customers, as appropriate?",
            2: "How do you ensure data and information integrity, reliability, accuracy, timeliness, security, and confidentiality?",
            3: "How do you keep your data and information availability mechanisms current with business needs and directions?",
            4: "How do you ensure that hardware and software are reliable and user friendly?",
            5: "How do you keep your software and hardware systems current with business needs and directions?",
        },
    },
    "PERFMGMT": {
        "dimension_name": "Performance Management Capability",
        "description": "Assess how the organization provides effective performance management systems for measuring, analyzing, aligning, and improving performance.",
        "items": {
            1: "Describe how your organization provides effective performance management systems for measuring, analyzing, aligning, and improving performance at all levels and in all parts of your organization.",
        },
    },
    "CUSTMGMT": {
        "dimension_name": "Customer Management Capability",
        "description": "Assess how the organization determines customer requirements and builds relationships to acquire, satisfy, and retain customers.",
        "items": {
            1: "Describe how your organization determines requirements, expectations, and preferences of customers and markets to ensure the continuing relevance of your products/services and to develop new opportunities.",
            2: "Describe how your organization builds relationships to acquire, satisfy, and retain customers and to develop new opportunities. Describe also how your organization determines customer satisfaction.",
        },
    },
    "PROCMGMT": {
        "dimension_name": "Process Management Capability",
        "description": "Assess how the organization designs, delivers, and manages key product, service, business, and operational support processes.",
        "items": {
            1: "Describe how your organization manages key processes for product and service design and delivery.",
            2: "Describe how your organization manages its key processes that lead to business growth and success.",
            3: "Describe how your organization manages its key processes that support your daily operations and your employees in delivering products and services.",
        },
    },
    # ----------------------------------------------------
    # 企業績效維度 (Firm Performance Results)
    # ----------------------------------------------------
    "CUSTPERF": {
        "dimension_name": "Customer-Focused Results",
        "description": "Assess the organization's key customer-focused performance results, customer satisfaction, and product/service performance.",
        "items": {
            1: "Summarize your organization's key customer-focused results, including customer satisfaction and product and service performance results. Segment your results by customer groups and market segments, as appropriate. Include appropriate comparative data.",
        },
    },
    "FINPERF": {
        "dimension_name": "Financial and Market Results",
        "description": "Assess the organization's key financial and marketplace performance results segmented by market segments.",
        "items": {
            1: "Summarize your organization's key financial and marketplace performance results by market segments, as appropriate. Include appropriate comparative data.",
        },
    },
    "HUMPERF": {
        "dimension_name": "Human Resource Results",
        "description": "Assess the organization's human resource results, employee well-being, satisfaction, development, and workforce diversity.",
        "items": {
            1: "Summarize your organization's key human resource results, including employee well-being, satisfaction, and development and work system performance. Segment your results to address the diversity of your workforce and the different types and categories of employees, as appropriate. Include appropriate comparative data.",
        },
    },
    "ORGEFFECT": {
        "dimension_name": "Organizational Effectiveness Results",
        "description": "Assess the organization's key performance results that contribute to organizational effectiveness.",
        "items": {
            1: "Summarize your organization's key performance results that contribute to the achievement of organizational effectiveness. Include appropriate comparative data.",
        },
    },
    # ----------------------------------------------------
    # 組織控制與領導維度 (Control & Leadership Variables)
    # ----------------------------------------------------
    "LEAD": {
        "dimension_name": "Leadership Quality",
        "description": "Assess how senior leaders guide the organization and review organizational performance.",
        "items": {
            1: "Describe how senior leaders guide your organization, including how they review organizational performance.",
        },
    },
    "STRAT": {
        "dimension_name": "Strategic Planning Quality",
        "description": "Assess how the organization develops strategic objectives, converts them into action plans, and projects future performance.",
        "items": {
            1: "Describe how your organization establishes its strategic objectives, including enhancing its competitive position and overall performance.",
            2: "Describe how your organization converts its strategic objectives into action plans. Summarize your organization's action plans and related key performance measures/indicators. Project your organization's future performance on these key performance measures/indicators.",
        },
    },
}

# ==========================================
# Morgan, Vorhies, and Mason (2009) 結構化獨立子題目問卷庫 (13 個維度，總共 50 題)
# ==========================================
MORGAN_2009_QUESTIONS = {
    # ----------------------------------------------------
    # 模組一：市場導向 (Market Orientation, MO)
    # ----------------------------------------------------
    "INTGEN": {
        "dimension_name": "Market Intelligence Generation",
        "description": "Assess the business unit's generation of market intelligence pertaining to customer needs, competitor moves, and broader market conditions.",
        "items": {
            1: "In this business unit we meet with customers at least once a year to find out what products/services they will need in the future.",
            2: "In this business unit, we do a lot of in-house market research.",
            3: "We poll end-users at least once a year to assess the quality of our products/services.",
            4: "We often talk with or survey those who can influence our end-users' purchases (e.g., retailers or distributors).",
            5: "In this business unit, intelligence on our competitors is generated independently by several departments.",
            6: "We periodically review the likely effect of changes in our business environment (e.g., regulations) on customers.",
        },
    },
    "INTDIS": {
        "dimension_name": "Market Intelligence Dissemination",
        "description": "Assess the interdepartmental and cross-functional dissemination of market intelligence and customer data across all organizational levels.",
        "items": {
            1: "We have interdepartmental meetings at least once a quarter to discuss market trends and developments.",
            2: "Marketing personnel in our business unit spend time discussing customers' future needs with other functional departments.",
            3: "Our business unit periodically circulates documents (e.g., reports, newsletters) that provide information on our customers.",
            4: "When something important happens to a major customer or market, the whole business unit knows about it in a short time.",
            5: "Data on customer satisfaction are disseminated at all levels in this business unit on a regular basis.",
        },
    },
    "RESP": {
        "dimension_name": "Responsiveness to Market Intelligence",
        "description": "Assess the organizational responsiveness, speed, and execution effectiveness in acting upon market intelligence.",
        "items": {
            1: "It takes us forever to decide how to respond to competitor price changes (Reverse coded).",
            2: "For various reasons, we tend to ignore changes in our customers' product/service needs (Reverse coded).",
            3: "We periodically review our product/service development efforts to ensure that they are in line with what customers want.",
            4: "If a major competitor were to launch an intensive campaign targeted at our customers, we would implement an immediate response.",
            5: "Customer complaints fall on deaf ears in this business unit (Reverse coded).",
            6: "Even if we came up with a great marketing plan, we probably would not be able to implement it in a timely fashion (Reverse coded).",
        },
    },
    # ----------------------------------------------------
    # 模組二：行銷能力 (Marketing Capabilities, MC)
    # ----------------------------------------------------
    "PRICING": {
        "dimension_name": "Pricing Capabilities",
        "description": "Assess the business unit's capabilities in pricing strategy, competitor price monitoring, and responsiveness relative to competitors.",
        "items": {
            1: "Using pricing skills and systems to respond quickly to market changes.",
            2: "Knowledge of competitors' pricing tactics.",
            3: "Doing an effective job of pricing products/services.",
            4: "Monitoring competitors' prices and price changes.",
        },
    },
    "PRODUCT": {
        "dimension_name": "Product Capabilities",
        "description": "Assess the capabilities in developing, launching, and managing new products and services relative to competitors.",
        "items": {
            1: "Ability to develop new products/services.",
            2: "Developing new products/services to exploit R&D investment.",
            3: "Successfully launching new products/services.",
            4: "Ensuring that product/service development efforts are responsive to customer needs.",
        },
    },
    "DISTRIB": {
        "dimension_name": "Distribution Capabilities",
        "description": "Assess the capabilities in channel management, distributor relationships, and service support relative to competitors.",
        "items": {
            1: "Strength of relationships with distributors.",
            2: "Attracting and retaining the best distributors.",
            3: "Adding value to our distributors' businesses.",
            4: "Providing high levels of service support to distributors.",
        },
    },
    "MKTCOMM": {
        "dimension_name": "Marketing Communication Capabilities",
        "description": "Assess advertising management, creative execution, PR skills, and brand image management processes relative to competitors.",
        "items": {
            1: "Developing and executing advertising programs.",
            2: "Advertising management and creative skills.",
            3: "Public relations skills.",
            4: "Brand image management skills and processes.",
        },
    },
    "SELLING": {
        "dimension_name": "Selling Capabilities",
        "description": "Assess salesforce training, management planning and control systems, and selling skills relative to competitors.",
        "items": {
            1: "Giving salespeople the training they need to be effective.",
            2: "Sales management planning and control systems.",
            3: "Selling skills of salespeople.",
            4: "Sales management skills.",
            5: "Providing effective sales support to the salesforce.",
        },
    },
    "MKTPLAN": {
        "dimension_name": "Marketing Planning Capabilities",
        "description": "Assess marketing planning processes, segmentation, targeting, and creative strategy development relative to competitors.",
        "items": {
            1: "Marketing planning skills.",
            2: "Ability to effectively segment and target market.",
            3: "Developing creative marketing strategies.",
            4: "Thoroughness of marketing planning processes.",
        },
    },
    "MKTIMPL": {
        "dimension_name": "Marketing Implementation Capabilities",
        "description": "Assess marketing resource allocation, program execution speed, and translating marketing strategies into action relative to competitors.",
        "items": {
            1: "Allocating marketing resources effectively.",
            2: "Organizing to deliver marketing programs effectively.",
            3: "Translating marketing strategies into action.",
            4: "Executing marketing strategies quickly.",
        },
    },
    # ----------------------------------------------------
    # 模組三：企業主觀績效 (Subjective Firm Performance)
    # ----------------------------------------------------
    "MKTEFF": {
        "dimension_name": "Market Effectiveness",
        "description": "Evaluate market effectiveness performance over the past year relative to major competitors.",
        "items": {
            1: "Market share growth relative to competition.",
            2: "Acquiring new customers.",
            3: "Increasing sales to current customers.",
            4: "Growth in sales revenue.",
        },
    },
    "PROFIT": {
        "dimension_name": "Profitability",
        "description": "Evaluate profitability and financial performance over the past year relative to major competitors.",
        "items": {
            1: "Business unit profitability.",
            2: "Return on investment (ROI).",
            3: "Return on sales (ROS).",
            4: "Reaching financial goals.",
        },
    },
}

# 問卷題目組合 (拒答率低)
QUESTIONS_SET = {
    # = = = SABHERWAL_2001 問卷題目 = = =
    "DEF": SABHERWAL_2001_QUESTIONS["DEF"],
    "ANALY": SABHERWAL_2001_QUESTIONS["ANALY"],
    "RSKAVR": SABHERWAL_2001_QUESTIONS["RSKAVR"],
    "FUT": SABHERWAL_2001_QUESTIONS["FUT"],
    # = = = MORGAN_2009 問卷題目 = = =
    "PRICING": MORGAN_2009_QUESTIONS["PRICING"],
    "PRODUCT": MORGAN_2009_QUESTIONS["PRODUCT"],
    "DISTRIB": MORGAN_2009_QUESTIONS["DISTRIB"],
    "MKTPLAN": MORGAN_2009_QUESTIONS["MKTPLAN"],
    "MKTIMPL": MORGAN_2009_QUESTIONS["MKTIMPL"],
    "MKTEFF": MORGAN_2009_QUESTIONS["MKTEFF"],
    # = = = MITHAS_2011 問卷題目 = = =
    "INFMGMT": MITHAS_2011_QUESTIONS["INFMGMT"],
    "PERFMGMT": MITHAS_2011_QUESTIONS["PERFMGMT"],
    "CUSTMGMT": MITHAS_2011_QUESTIONS["CUSTMGMT"],
    "PROCMGMT": MITHAS_2011_QUESTIONS["PROCMGMT"],
    "CUSTPERF": MITHAS_2011_QUESTIONS["CUSTPERF"],
    "FINPERF": MITHAS_2011_QUESTIONS["FINPERF"],
    "ORGEFFECT": MITHAS_2011_QUESTIONS["ORGEFFECT"],
    "LEAD": MITHAS_2011_QUESTIONS["LEAD"],
    "STRAT": MITHAS_2011_QUESTIONS["STRAT"],
}

# 💡 Step 4 答題結構化 Override (新增 can_answer 拒答標記)
OVERRIDE_SURVEY_RESPONSE = build_structured_output_override(
    schema_name="survey_dimension_response",
    schema_properties={
        "dimension_tag": {
            "type": "string",
            "description": "Questionnaire construct or dimension tag (e.g., DEF, ANALY, INFMGMT).",
        },
        "dimension_avg_score": {
            "type": "number",
            "description": "Arithmetic mean score of all validly answered sub-items in this dimension (1.0 to 5.0; 0 if all sub-items are abstained).",
        },
        "item_scores": {
            "type": "array",
            "description": "List of independent Likert ratings, item statements, and factual justifications for each sub-item in this dimension.",
            "items": {
                "type": "object",
                "properties": {
                    "item_number": {
                        "type": "integer",
                        "description": "Sub-item sequential number (e.g., 1, 2, 3, 4).",
                    },
                    "statement": {
                        "type": "string",
                        "description": "The verbatim question statement or prompt of this sub-item.",
                    },
                    "can_answer": {
                        "type": "boolean",
                        "description": "True if sufficient empirical evidence exists to assess the item; false if the item cannot be evaluated due to total lack of evidence (abstain/refusal).",
                    },
                    "likert_score": {
                        "type": "number",
                        "description": "1 to 5 Likert rating for this sub-item; 0 if abstained (can_answer=false).",
                    },
                    "justification": {
                        "type": "string",
                        "description": "Factual justification grounded strictly in verified disclosures, or concise explanation of why public evidence is insufficient if abstained (approx. 50-200 words).",
                    },
                },
                "required": [
                    "item_number",
                    "statement",
                    "can_answer",
                    "likert_score",
                    "justification",
                ],
                "additionalProperties": False,
            },
        },
    },
    required_keys=["dimension_tag", "dimension_avg_score", "item_scores"],
)


# 💡 Step 6 提示詞重構 Schema
OVERRIDE_REFINED_SKELETON = build_structured_output_override(
    schema_name="refined_skeleton_response",
    schema_properties={
        "evolution_reflection": {
            "type": "string",
            "description": (
                "Diagnostic reflection written strictly in professional ENGLISH. "
                "Analyze the structural and semantic deficiencies of the previous template based on the diagnostic failure notes, "
                "and explain the evolutionary rationale behind the mutations introduced in the new template."
            ),
        },
        "optimized_template": {
            "type": "string",
            "description": (
                "The refined generalizable COMPANY_PROMPT_TEMPLATE skeleton string strictly in professional ENGLISH. "
                "Must 100% preserve all 13 variable placeholders verbatim: {company}, {business_segment}, {market_segment}, "
                "{product_or_service}, {core_technology_or_platform}, {financial_metric}, {rd_expense}, {capex}, "
                "{opex}, {supply_chain_partner}, {cooperation_scope}, {strategic_initiative}, {risk_factor}. "
                "Strictly NO markdown headers (like # COMPANY_PROMPT_TEMPLATE), NO tables, NO commentary, and NO non-English characters."
            ),
        },
    },
    required_keys=["evolution_reflection", "optimized_template"],
)


# ==========================================
# 5. 整合型動態串流管理類別 (IntegratedMarkdownStreamer)
# ==========================================
class IntegratedMarkdownStreamer:
    """低成本原始文字串流器，結束時才做一次 Markdown 渲染。"""

    def __init__(self):
        self.console = console
        self.markdown_text = ""
        self._reasoning_started = False
        self.last_tool_results = []
        self._raw_output_started = False

    def update_markdown_throttled(self, append_text: str, force: bool = False):
        """串流期間只輸出原始文字，避免每個 token 重新解析整份 Markdown。"""
        if not append_text:
            return

        self.markdown_text += append_text
        self.console.file.write(append_text)
        self.console.file.flush()
        self._raw_output_started = True

    def on_tool_start(self, tool_call_id, name, args, **kwargs):
        try:
            parsed_args = safe_parse_json(args) if not isinstance(args, dict) else args
            formatted_args = (
                json.dumps(parsed_args, indent=2, ensure_ascii=False)
                if parsed_args
                else str(args)
            )
        except Exception:
            formatted_args = str(args)

        tool_start_md = f"\n\n---\n### 🚀 [TOOL START] `{name}` (ID: `{tool_call_id}`)\n**⚙️ 傳入參數**:\n```json\n{formatted_args}\n```\n"
        self.update_markdown_throttled(tool_start_md, force=True)

    def on_tool_progress(self, tool_call_id, message, **kwargs):
        progress_md = f"* ⏳ [執行進度] {message}\n"
        self.update_markdown_throttled(progress_md, force=True)

    def on_tool_complete(self, tool_call_id, name, args, result, **kwargs):
        parsed_args = safe_parse_json(args) if not isinstance(args, dict) else args
        query_str = (
            parsed_args.get("query", "") if isinstance(parsed_args, dict) else str(args)
        )
        self.last_tool_results.append({"query": query_str, "result": result})

        try:
            parsed_result = safe_parse_json(result)
            content = (
                parsed_result.get("structuredContent", parsed_result)
                if isinstance(parsed_result, dict)
                else parsed_result
            )
            formatted_result = (
                json.dumps(content, indent=2, ensure_ascii=False)
                if isinstance(content, dict)
                else str(result)
            )
        except Exception:
            formatted_result = str(result)

        tool_complete_md = f"\n### ⏪ [TOOL COMPLETE] `{name}` (ID: `{tool_call_id}`)\n**📦 執行結果**:\n```json\n{formatted_result}\n```\n---\n\n"
        self.update_markdown_throttled(tool_complete_md, force=True)

    def on_reasoning(self, thinking_chunk, **kwargs):
        if thinking_chunk is not None:
            if not self._reasoning_started:
                self.update_markdown_throttled(
                    "\n\n> 🧠 **思維鏈推理中...**\n> ", force=True
                )
                self._reasoning_started = True
            chunk_formatted = thinking_chunk.replace("\n", "\n> ")
            self.update_markdown_throttled(chunk_formatted)

    def on_token(self, token, **kwargs):
        if token is None:
            return
        if self._reasoning_started:
            self.update_markdown_throttled("\n\n---\n\n", force=True)
            self._reasoning_started = False
        # 💡 以 80ms 節流串流輸出 Token，API 送多快就顯示多快！
        self.update_markdown_throttled(token)

    def close(self):
        if self._raw_output_started:
            self.console.file.write("\n\n")
            self.console.file.flush()

        if self.markdown_text:
            self.console.print(Markdown(self.markdown_text))

        self.markdown_text = ""
        self._reasoning_started = False
        self._raw_output_started = False


# ==========================================
# 6. 輔助函數：Graphiti RAG 預處理過濾器與 RAG 原生 5 大指標計算
# ==========================================
def parse_graphiti_rag_response(raw_response_data: Any, threshold: float = 0.45) -> str:
    data = safe_parse_json(raw_response_data)
    if not data or not isinstance(data, dict):
        return str(raw_response_data)[:1500]

    facts_list = (
        data.get("result", {}).get("facts", [])
        if "result" in data
        else data.get("facts", [])
    )
    valid_facts_md = []
    for item in facts_list:
        if not isinstance(item, dict):
            continue
        scores = item.get("reranker_scores", {}) or {}
        max_score = max(
            scores.get("node_reranker_scores") or 0.0,
            scores.get("edge_reranker_scores") or 0.0,
        )

        if max_score >= threshold:
            raw_fact = str(item.get("fact", "")).strip()
            fact_text = re.sub(r"^\s*\[L\d+[^\]]*\]\s*", "", raw_fact).strip()
            provenance = item.get("provenance", {}) or {}
            fact_source = str(provenance.get("fact_source", "無原始段落出處")).strip()

            valid_facts_md.append(
                f"### [Reranker Score: {max_score:.4f}]\n- **客觀事實**: {fact_text}\n- **原始段落**: {fact_source}\n"
            )
    return "\n".join(valid_facts_md) if valid_facts_md else "【未找到高於臨界值的事實】"


def extract_facts_and_sources_from_raw_results(
    tool_results: list, threshold: float = 0.45
) -> Tuple[List[str], str, List[Dict[str, Any]], float]:
    """
    💡 深度解析：提取事實、出處、原始項目，以及 Server 頂層新增的 context_relevance_score (總體上下文相關性)
    """
    retrieved_facts = []
    provenance_sources = []
    qualified_items = []
    context_relevance_scores = []
    seen_facts = set()
    seen_sources_normalized = set()

    for item_data in tool_results:
        raw_res = (
            item_data.get("result")
            if isinstance(item_data, dict) and "result" in item_data
            else item_data
        )
        parsed_json = safe_parse_json(raw_res) if isinstance(raw_res, str) else raw_res
        if not isinstance(parsed_json, dict):
            continue

        content = parsed_json.get("structuredContent", parsed_json)
        if isinstance(content, str):
            content = safe_parse_json(content) or {}

        inner_result = (
            content.get("result", content) if isinstance(content, dict) else {}
        )
        if isinstance(inner_result, str):
            inner_result = safe_parse_json(inner_result) or {}

        # 💡 提取 Server 頂層新增的 context_relevance_score (總體事實與 Query 關聯性)
        if isinstance(inner_result, dict):
            cr_score = inner_result.get("context_relevance_score")
            if cr_score is not None:
                context_relevance_scores.append(float(cr_score))
            facts_list = inner_result.get("facts", [])
        else:
            facts_list = []

        for item in facts_list:
            if not isinstance(item, dict):
                continue
            qualified_items.append(item)

            raw_fact = str(item.get("fact", "")).strip()
            fact_text = re.sub(r"^\s*\[L\d+[^\]]*\]\s*", "", raw_fact).strip()
            fact_source = str(item.get("provenance", {}).get("fact_source", "")).strip()

            if fact_text and fact_text not in seen_facts:
                seen_facts.add(fact_text)
                retrieved_facts.append(fact_text)

            if fact_source:
                norm_s = re.sub(r"\s+", " ", fact_source).strip()
                if norm_s not in seen_sources_normalized:
                    seen_sources_normalized.add(norm_s)
                    provenance_sources.append(fact_source)

    sources_str = "\n\n---\n\n".join(provenance_sources) if provenance_sources else ""
    overall_cr_score = (
        float(np.mean(context_relevance_scores)) if context_relevance_scores else 0.0
    )

    return retrieved_facts, sources_str, qualified_items, overall_cr_score


def compute_rag_native_metrics(
    raw_fact_items: List[Dict[str, Any]],
    context_relevance_score: Optional[float] = None,
) -> Dict[str, float]:
    """
    💡 計算 RAG 原生 5 大指標 (徹底修復 0.0 分數判定漏洞與死代碼)：
    1. Cross-Encoder Reranker 分數 (排序精準度)
    2. Fact ↔ Source Text 餘弦相似度 (單條事實溯源真實性)
    3. Query ↔ Source Text 餘弦相似度 (單次查詢溯源關聯性)
    4. Query ↔ Fact 餘弦相似度 (單條事實關聯性)
    5. context_relevance_score (Server 端總體 Facts 上下文與 Query 關聯度)
    """
    if not raw_fact_items and context_relevance_score is None:
        return {
            "reranker_score": 0.0,
            "fact_source_similarity": 0.0,
            "query_source_similarity": 0.0,
            "query_fact_similarity": 0.0,
            "context_relevance_score": 0.0,
            "avg": 0.0,
        }

    reranker_scores = []
    fact_source_sims = []
    query_source_sims = []
    query_fact_sims = []

    for item in raw_fact_items:
        scores = item.get("reranker_scores", {}) or {}
        edge_score = scores.get("edge_reranker_scores")
        node_score = scores.get("node_reranker_scores")

        # 1. Reranker 分數 (取有效值之最大者)
        valid_r = [float(s) for s in [edge_score, node_score] if s is not None]
        if valid_r:
            reranker_scores.append(max(valid_r))

        prov = item.get("provenance", {}) or {}

        # 2. Fact ↔ Source 相似度
        f_s_sim = prov.get("fact_similarity_score")
        if f_s_sim is not None:
            fact_source_sims.append(float(f_s_sim))

        # 3. Query ↔ Source 相似度
        q_s_sim = prov.get("query_similarity_score")
        if q_s_sim is not None:
            query_source_sims.append(float(q_s_sim))

        # 4. Query ↔ Fact 相似度
        q_f_sim = prov.get("query_to_fact_similarity_score")
        if q_f_sim is not None:
            query_fact_sims.append(float(q_f_sim))

    r_avg = float(np.mean(reranker_scores)) if reranker_scores else 0.0
    fs_avg = float(np.mean(fact_source_sims)) if fact_source_sims else 0.0
    qs_avg = float(np.mean(query_source_sims)) if query_source_sims else 0.0
    qf_avg = float(np.mean(query_fact_sims)) if query_fact_sims else 0.0

    # 💡 5. 綜合平均：若傳入 context_relevance_score (即使是 0.0 也如實納入) 則 5 項平均，否則 4 項平均
    cr_val = (
        float(context_relevance_score) if context_relevance_score is not None else 0.0
    )
    if context_relevance_score is not None:
        native_avg = (r_avg + fs_avg + qs_avg + qf_avg + cr_val) / 5.0
    else:
        native_avg = (r_avg + fs_avg + qs_avg + qf_avg) / 4.0

    return {
        "reranker_score": r_avg,
        "fact_source_similarity": fs_avg,
        "query_source_similarity": qs_avg,
        "query_fact_similarity": qf_avg,
        "context_relevance_score": cr_val,
        "avg": native_avg,
    }


# ==========================================
# 6.5. 連線中斷自動等待重試與通用評估函式
# ==========================================
async def safe_retry_ascore(
    scorer: Any,
    kwargs: dict,
    max_retries: int = 5,
    retry_delay: float = 3.0,
    default_val: float = 0.0,
) -> float:
    """💡 僅對真正網路/限流異常重試，失敗保底客觀給予 0.0 分，杜絕報錯偽達標"""
    for attempt in range(1, max_retries + 1):
        try:
            res = await scorer.ascore(**kwargs)
            if res is not None and getattr(res, "value", None) is not None:
                val = float(res.value)
                return val if not math.isnan(val) else default_val
            return default_val
        except Exception as e:
            err_msg = str(e)
            # 💡 補齊 rate_limit 關鍵字，確保 OpenAI 429 能正常重試
            is_net_err = any(
                k in err_msg.lower()
                for k in [
                    "connection",
                    "timeout",
                    "connect",
                    "429",
                    "503",
                    "502",
                    "rate_limit",
                    "ratelimit",
                ]
            )

            # 只在網路或限流時重試等待
            if attempt < max_retries and is_net_err:
                console.print(
                    f"   ⏳ [網路連線抖動或觸發限流，正在等待 {retry_delay:.0f} 秒後自動重試 ({attempt}/{max_retries})]：{err_msg}"
                )
                await asyncio.sleep(retry_delay)
            else:
                console.print(f"   ⚠️ [評估調用異常，客觀判定為 0.0 分]：{err_msg}")
                return default_val
    return default_val


# 💡 2. 簡化生成品質評估函式 (完全不需要 reference，0 雜訊干擾)
async def eval_generation_quality_async(
    query: str, answer: str, contexts: List[str]
) -> Dict[str, float]:
    """非同步評估生成品質 (無假字串，無事實時 Faithfulness 嚴格判定為 0.0)"""
    clean_ctx = [c.strip() for c in contexts if c and c.strip()]

    # 1. 相關度 (Query ↔ Response)
    rel = await safe_retry_ascore(
        scorer_relevancy, {"user_input": query, "response": answer}
    )

    # 2. 忠實度 (Fact ↔ Response)
    if not clean_ctx:
        # 💡 若無檢索事實，回答在定義上即無事實依據，忠實度嚴格為 0.0，不傳任何假文字！
        faith = 0.0
    else:
        faith = await safe_retry_ascore(
            scorer_faithfulness,
            {"user_input": query, "response": answer, "retrieved_contexts": clean_ctx},
        )

    console.print(
        f"   │  ├─ Response Relevancy      : [bold green]{rel:.4f}[/bold green]"
    )
    console.print(
        f"   │  ├─ Faithfulness            : [bold green]{faith:.4f}[/bold green]"
    )

    return {"relevancy": rel, "faithfulness": faith, "avg": (rel + faith) / 2.0}


# async def eval_retrieval_quality_async(
#     query: str, contexts: List[str], reference: str
# ) -> Dict[str, float]:
#     """非同步評估檢索品質 (含連線中斷自動重試)"""
#     clean_ctx = [c.strip() for c in contexts if c and c.strip()]
#     if not clean_ctx:
#         clean_ctx = ["No factual context retrieved."]
#     clean_ref = (
#         reference.strip()
#         if (reference and reference.strip())
#         else "\n\n".join(clean_ctx)
#     )

#     p = await safe_retry_ascore(
#         scorer_precision,
#         {"user_input": query, "reference": clean_ref, "retrieved_contexts": clean_ctx},
#         max_retries=5,
#         retry_delay=3.0,
#     )
#     r = await safe_retry_ascore(
#         scorer_recall,
#         {"user_input": query, "reference": clean_ref, "retrieved_contexts": clean_ctx},
#         max_retries=5,
#         retry_delay=3.0,
#     )
#     er = await safe_retry_ascore(
#         scorer_entity_recall,
#         {"reference": clean_ref, "retrieved_contexts": clean_ctx},
#         max_retries=5,
#         retry_delay=3.0,
#     )

#     return {"precision": p, "recall": r, "entity_recall": er, "avg": (p + r + er) / 3.0}


# ==========================================
# 8. 主研究管線控制類別
# ==========================================
class ResearchPipeline:
    def __init__(
        self,
        db: SessionDB,
        model: str = "gpt-5.6-luna",
        use_mock_rag: bool = USE_MOCK_RAG,
    ):
        self.db = db
        self.model = model
        self.use_mock_rag = use_mock_rag
        self.streamer = IntegratedMarkdownStreamer()
        self.formatter_instruction = STEP3_FORMATTER_INSTRUCTION
        self.current_company_id = ""
        self.agent: AIAgent = None

    def save_checkpoint(
        self, report: Dict[str, Any], company_id: str, suffix: str = ""
    ):
        """即時檢核點存檔 —— 同步產出原始全量日誌與簡報專用摘要"""
        tag = f"_{suffix}" if suffix else ""
        report_filename = f"./report_{CURRENT_STUDY}_{company_id}{tag}.json"
        try:
            with open(report_filename, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            console.print(f"  💾 [即時存檔成功] 已更新報表檔案: {report_filename}")

            # 💡 當全流程存檔或有實質數據時，同步產出可直接報告用的 _EXECUTIVE.json 與 _SUMMARY.md
            if suffix in ["FULL_PIPELINE", "PRE_ESTABLISHED"]:
                self.save_presentation_report(report, company_id)

        except Exception as e:
            console.print(f"  ⚠️ [存檔異常]: {e}")

    def load_cached_profile_steps(
        self,
        company_id: str,
        source_study: str | None = None,
        source_company: str | None = None,
    ) -> Optional[Dict[str, Any]]:
        """從磁碟載入歷史報告資產，精準依據最高分世代提取最優骨架"""
        target_study = source_study or CURRENT_STUDY
        target_comp = source_company or company_id

        patterns = [
            f"./report_{target_study}_{target_comp}_FULL_PIPELINE.json",
            f"./report_{target_study}_{target_comp}_EXECUTIVE.json",
        ]

        for pattern in patterns:
            for fpath in glob.glob(pattern):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    s1 = data.get("step1_retrieval")
                    s2 = data.get("step2_baseline", {})
                    s3 = data.get("step3_formatting", {}) or data.get(
                        "final_company_prompt", {}
                    )
                    summary = data.get("final_experimental_summary", {})
                    generations = data.get("generations", [])

                    opt_prompt = ""
                    if isinstance(s3, dict):
                        opt_prompt = s3.get("optimized_prompt_xml") or s3.get(
                            "xml_system_prompt", ""
                        )

                    # 💡 【核心邏輯】：精準依據最高分世代 (best_generation_reached) 提取該代作答使用的骨架！
                    best_skeleton = ""
                    has_real_mutation = False

                    # 1. 優先從最高分世代抓取其使用的 template_skeleton_used
                    best_gen_idx = summary.get("best_generation_reached")
                    if isinstance(generations, list) and generations:
                        if best_gen_idx is not None and 0 <= int(best_gen_idx) < len(
                            generations
                        ):
                            target_gen_obj = generations[int(best_gen_idx)]
                            if isinstance(target_gen_obj, dict):
                                best_skeleton = target_gen_obj.get(
                                    "template_skeleton_used", ""
                                )
                                has_real_mutation = bool(
                                    int(best_gen_idx) > 0
                                    or target_gen_obj.get("step6_evolution", {}).get(
                                        "mutated_template"
                                    )
                                )

                    # 2. 備援：若世代陣列查無資料，從 summary 欄位直接提取
                    if not best_skeleton:
                        skel_candidate = summary.get(
                            "best_template_skeleton"
                        ) or summary.get("final_template_skeleton")
                        if skel_candidate:
                            best_skeleton = str(skel_candidate).strip()
                            has_real_mutation = True

                    entities = (
                        s1.get("entities_extracted", {}) if isinstance(s1, dict) else {}
                    )

                    if entities or opt_prompt or best_skeleton:
                        return {
                            "source_file": fpath,
                            "source_study": target_study,
                            "source_company": target_comp,
                            "step1_retrieval": (s1 if isinstance(s1, dict) else {}),
                            "step2_baseline": (s2 if isinstance(s2, dict) else {}),
                            "step3_formatting": (s3 if isinstance(s3, dict) else {}),
                            "optimized_prompt_xml": opt_prompt.strip(),
                            "mutated_skeleton": best_skeleton,  # 💡 傳出最高分世代使用的骨架！
                            "has_step6_mutation": has_real_mutation,
                            "entities": entities,
                            "generations": (
                                generations if isinstance(generations, list) else []
                            ),
                            "final_experimental_summary": (
                                summary if isinstance(summary, dict) else {}
                            ),
                        }
                except json.JSONDecodeError as je:
                    console.print(
                        f"  ⚠️ [快取解析警告] 檔案損毀或非合法 JSON: {fpath} ({je})"
                    )
                except Exception as e:
                    console.print(f"  ⚠️ [快取讀取異常] {fpath}: {e}")
        return None

    def save_presentation_report(self, full_report: Dict[str, Any], company_id: str):
        """💡 自動產出全步驟細項指標透明化的報告 JSON (_EXECUTIVE.json) 與 Markdown (_SUMMARY.md)"""
        try:
            summary = full_report.get("final_experimental_summary", {})
            step1 = full_report.get("step1_retrieval", {})
            step3 = full_report.get("step3_formatting", {})
            generations = full_report.get("generations", [])

            # 💡 【核心容錯】：若手動中斷導致 summary 未結算，自動從世代清單回溯最高分資料
            best_gen = summary.get("best_generation_reached", 0)
            best_score = summary.get("best_step5_score", 0.0)
            best_details = summary.get("detailed_best_report", [])

            if not best_details and generations:
                valid_gens = [
                    g
                    for g in generations
                    if isinstance(g, dict)
                    and g.get("step5_evaluation", {}).get("detailed_report")
                ]
                if valid_gens:
                    best_g_obj = max(
                        valid_gens,
                        key=lambda x: x.get("step5_evaluation", {}).get(
                            "avg_score", 0.0
                        ),
                    )
                    best_gen = best_g_obj.get("generation_index", 0)
                    best_score = best_g_obj.get("step5_evaluation", {}).get(
                        "avg_score", 0.0
                    )
                    best_details = best_g_obj.get("step5_evaluation", {}).get(
                        "detailed_report", []
                    )

            # 提取 Step 6 最終優化泛用骨架
            final_template_skeleton = summary.get("final_template_skeleton", "")
            if not final_template_skeleton and generations:
                for g in reversed(generations):
                    if isinstance(g, dict):
                        mutated = g.get("step6_evolution", {}).get(
                            "mutated_template", ""
                        )
                        if mutated:
                            final_template_skeleton = mutated
                            break
                if not final_template_skeleton and isinstance(generations[0], dict):
                    final_template_skeleton = generations[0].get(
                        "template_skeleton_used", ""
                    )

            # 提取 Step 3 實例化 Company Prompt (XML)
            final_prompt_xml = ""
            if (
                generations
                and best_gen < len(generations)
                and isinstance(generations[best_gen], dict)
            ):
                final_prompt_xml = (
                    generations[best_gen]
                    .get("step3_formatting", {})
                    .get("optimized_prompt_xml", "")
                )
            if not final_prompt_xml:
                final_prompt_xml = step3.get("optimized_prompt_xml", "")

            # ----------------------------------------------------
            # 統計計算：Step 1 與 Step 5 全域與細項平均
            # ----------------------------------------------------
            # 1. Step 1 的 8 大細項指標全域平均計算
            tag_details_list = [
                t
                for t in step1.get("tag_evaluation_details", [])
                if isinstance(t, dict)
            ]

            s1_reranker_avg = (
                float(
                    np.mean(
                        [
                            t.get("rag_native_metrics", {}).get("reranker_score", 0.0)
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )
            s1_context_rel_avg = (
                float(
                    np.mean(
                        [
                            t.get("rag_native_metrics", {}).get(
                                "context_relevance_score", 0.0
                            )
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )
            s1_fact_src_avg = (
                float(
                    np.mean(
                        [
                            t.get("rag_native_metrics", {}).get(
                                "fact_source_similarity", 0.0
                            )
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )
            s1_query_fact_avg = (
                float(
                    np.mean(
                        [
                            t.get("rag_native_metrics", {}).get(
                                "query_fact_similarity", 0.0
                            )
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )
            s1_query_src_avg = (
                float(
                    np.mean(
                        [
                            t.get("rag_native_metrics", {}).get(
                                "query_source_similarity", 0.0
                            )
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )

            s1_faith_avg = (
                float(
                    np.mean(
                        [
                            t.get("ragas_metrics", {}).get("faithfulness", 0.0)
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )
            s1_qrel_avg = (
                float(
                    np.mean(
                        [
                            t.get("ragas_metrics", {}).get("query_relevancy", 0.0)
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )
            s1_trel_avg = (
                float(
                    np.mean(
                        [
                            t.get("ragas_metrics", {}).get("tag_relevancy", 0.0)
                            for t in tag_details_list
                        ]
                    )
                )
                if tag_details_list
                else 0.0
            )

            # 2. Step 5 宏觀指標均值計算
            best_native_avg = (
                float(
                    np.mean(
                        [
                            d.get("rag_native_metrics", {}).get("avg", 0.0)
                            for d in best_details
                        ]
                    )
                )
                if best_details
                else 0.0
            )
            best_ragas_avg = (
                float(
                    np.mean(
                        [
                            d.get("ragas_metrics", {}).get("avg", 0.0)
                            for d in best_details
                        ]
                    )
                )
                if best_details
                else 0.0
            )
            best_faith_avg = (
                float(
                    np.mean(
                        [
                            d.get("ragas_metrics", {}).get("faithfulness", 0.0)
                            for d in best_details
                        ]
                    )
                )
                if best_details
                else 0.0
            )
            best_rel_avg = (
                float(
                    np.mean(
                        [
                            d.get("ragas_metrics", {}).get("relevancy", 0.0)
                            for d in best_details
                        ]
                    )
                )
                if best_details
                else 0.0
            )
            valid_likert_scores = [
                d.get("dimension_avg_score", 0.0)
                for d in best_details
                if d.get("dimension_avg_score", 0.0) > 0
            ]
            best_likert_avg = (
                float(np.mean(valid_likert_scores)) if valid_likert_scores else 0.0
            )

            # ----------------------------------------------------
            # 1. 組裝指標全透明版 Executive JSON
            # ----------------------------------------------------
            executive_data: Dict[str, Any] = {
                "metadata": {
                    "company_id": company_id,
                    "target_study": CURRENT_STUDY,
                    "target_threshold": TARGET_SUCCESS_THRESHOLD,
                    "convergence_status": "CONVERGED"
                    if best_score >= TARGET_SUCCESS_THRESHOLD
                    else "NOT_CONVERGED",
                    "best_generation": best_gen,
                    "overall_best_composite_score": round(best_score, 4),
                    # 💡 各步驟整體平均分數總覽
                    "all_steps_average_scores": {
                        "step1_composite_avg": round(
                            step1.get("combined_score", 0.0), 4
                        ),
                        "step1_rag_native_avg": round(
                            step1.get("rag_native_metrics", {}).get("avg", 0.0), 4
                        ),
                        "step1_ragas_generation_avg": round(
                            step1.get("ragas_metrics", {}).get("avg", 0.0), 4
                        ),
                        "step3_composite_score": round(
                            step3.get("combined_score", 0.0), 4
                        ),
                        "step3_structural_score": round(
                            step3.get("structural_score", 0.0), 2
                        ),
                        "step3_faithfulness": round(step3.get("faithfulness", 0.0), 4),
                        "step5_composite_score": round(best_score, 4),
                        "step5_rag_native_avg": round(best_native_avg, 4),
                        "step5_ragas_generation_avg": round(best_ragas_avg, 4),
                        "step5_likert_scale_avg": round(best_likert_avg, 2),
                    },
                    "interrupted_manually": full_report.get(
                        "pipeline_interrupted_manually", False
                    ),
                },
                "final_company_prompt": {
                    "final_template_skeleton": final_template_skeleton,
                    "xml_system_prompt": final_prompt_xml,
                    "composite_quality_score": round(
                        step3.get("combined_score", 0.0), 4
                    ),
                    "structural_compliance_score": round(
                        step3.get("structural_score", 0.0), 2
                    ),
                    "fact_faithfulness_score": round(step3.get("faithfulness", 0.0), 4),
                },
                "step1_extraction_summary": {
                    "composite_score": round(step1.get("combined_score", 0.0), 4),
                    # 💡 完整展開 RAG 原生 5 大指標之全域平均
                    "rag_native_submetrics_avg": {
                        "composite_avg": round(
                            step1.get("rag_native_metrics", {}).get("avg", 0.0), 4
                        ),
                        "reranker_score": round(s1_reranker_avg, 4),
                        "context_relevance_score": round(s1_context_rel_avg, 4),
                        "fact_source_similarity": round(s1_fact_src_avg, 4),
                        "query_fact_similarity": round(s1_query_fact_avg, 4),
                        "query_source_similarity": round(s1_query_src_avg, 4),
                    },
                    # 💡 完整展開 Ragas 生成 3 大指標之全域平均
                    "ragas_submetrics_avg": {
                        "composite_avg": round(
                            step1.get("ragas_metrics", {}).get("avg", 0.0), 4
                        ),
                        "faithfulness": round(s1_faith_avg, 4),
                        "query_relevancy": round(s1_qrel_avg, 4),
                        "tag_relevancy": round(s1_trel_avg, 4),
                    },
                    "tags": [
                        {
                            "key": t.get("tag_key", ""),
                            "name": t.get(
                                "tag_name", str(t.get("tag_key", "")).replace("_", " ")
                            ),
                            "composite_score": round(t.get("combined_score", 0.0), 4),
                            "rag_native_metrics": {
                                "composite_avg": round(
                                    t.get("rag_native_metrics", {}).get("avg", 0.0), 4
                                ),
                                "reranker_score": round(
                                    t.get("rag_native_metrics", {}).get(
                                        "reranker_score", 0.0
                                    ),
                                    4,
                                ),
                                "context_relevance_score": round(
                                    t.get("rag_native_metrics", {}).get(
                                        "context_relevance_score", 0.0
                                    ),
                                    4,
                                ),
                                "fact_source_similarity": round(
                                    t.get("rag_native_metrics", {}).get(
                                        "fact_source_similarity", 0.0
                                    ),
                                    4,
                                ),
                                "query_source_similarity": round(
                                    t.get("rag_native_metrics", {}).get(
                                        "query_source_similarity", 0.0
                                    ),
                                    4,
                                ),
                                "query_fact_similarity": round(
                                    t.get("rag_native_metrics", {}).get(
                                        "query_fact_similarity", 0.0
                                    ),
                                    4,
                                ),
                            },
                            "ragas_metrics": {
                                "composite_avg": round(
                                    t.get("ragas_metrics", {}).get("avg", 0.0), 4
                                ),
                                "faithfulness": round(
                                    t.get("ragas_metrics", {}).get("faithfulness", 0.0),
                                    4,
                                ),
                                "query_relevancy": round(
                                    t.get("ragas_metrics", {}).get(
                                        "query_relevancy", 0.0
                                    ),
                                    4,
                                ),
                                "tag_relevancy": round(
                                    t.get("ragas_metrics", {}).get(
                                        "tag_relevancy", 0.0
                                    ),
                                    4,
                                ),
                            },
                            "extracted_text": t.get("generated_text", ""),
                        }
                        for t in step1.get("tag_evaluation_details", [])
                        if isinstance(t, dict)
                    ],
                },
                "step3_persona_quality": {
                    "composite_score": round(step3.get("combined_score", 0.0), 4),
                    "structural_score": round(step3.get("structural_score", 0.0), 2),
                    "faithfulness": round(step3.get("faithfulness", 0.0), 4),
                },
                "survey_dimensions_evaluation": [
                    {
                        "dimension_tag": item.get("dimension_tag", ""),
                        "dimension_name": item.get("dimension_name", ""),
                        "likert_score": round(item.get("dimension_avg_score", 0.0), 2),
                        "composite_score": round(item.get("combined_score", 0.0), 4),
                        "rag_native_metrics": {
                            "composite_avg": round(
                                item.get("rag_native_metrics", {}).get("avg", 0.0), 4
                            ),
                            "reranker_score": round(
                                item.get("rag_native_metrics", {}).get(
                                    "reranker_score", 0.0
                                ),
                                4,
                            ),
                            "context_relevance_score": round(
                                item.get("rag_native_metrics", {}).get(
                                    "context_relevance_score", 0.0
                                ),
                                4,
                            ),
                            "fact_source_similarity": round(
                                item.get("rag_native_metrics", {}).get(
                                    "fact_source_similarity", 0.0
                                ),
                                4,
                            ),
                            "query_source_similarity": round(
                                item.get("rag_native_metrics", {}).get(
                                    "query_source_similarity", 0.0
                                ),
                                4,
                            ),
                            "query_fact_similarity": round(
                                item.get("rag_native_metrics", {}).get(
                                    "query_fact_similarity", 0.0
                                ),
                                4,
                            ),
                        },
                        "ragas_metrics": {
                            "composite_avg": round(
                                item.get("ragas_metrics", {}).get("avg", 0.0), 4
                            ),
                            "faithfulness": round(
                                item.get("ragas_metrics", {}).get("faithfulness", 0.0),
                                4,
                            ),
                            "relevancy": round(
                                item.get("ragas_metrics", {}).get("relevancy", 0.0), 4
                            ),
                        },
                        "sub_items": [
                            {
                                "item_number": sub.get("item_number", ""),
                                "statement": sub.get("statement", ""),
                                "likert_score": sub.get("likert_score"),
                                "can_answer": sub.get("can_answer", True),
                                "status": sub.get("status", "evaluated"),
                                "faithfulness": round(sub["faithfulness"], 4)
                                if sub.get("faithfulness") is not None
                                else None,
                                "relevancy": round(sub["relevancy"], 4)
                                if sub.get("relevancy") is not None
                                else None,
                                "justification": sub.get("justification", ""),
                            }
                            for sub in item.get("sub_items_evaluation", [])
                            if isinstance(sub, dict)
                        ],
                    }
                    for item in best_details
                    if isinstance(item, dict)
                ],
                "evolution_trajectory": [
                    {
                        "generation": g.get("generation_index", 0),
                        "composite_score": round(
                            g.get("step5_evaluation", {}).get("avg_score", 0.0), 4
                        ),
                        "rag_native_avg": (
                            round(
                                float(
                                    np.mean(
                                        [
                                            d.get("rag_native_metrics", {}).get(
                                                "avg", 0.0
                                            )
                                            for d in g.get("step5_evaluation", {}).get(
                                                "detailed_report", []
                                            )
                                        ]
                                    )
                                ),
                                4,
                            )
                            if g.get("step5_evaluation", {}).get("detailed_report")
                            else 0.0
                        ),
                        "ragas_avg": (
                            round(
                                float(
                                    np.mean(
                                        [
                                            d.get("ragas_metrics", {}).get("avg", 0.0)
                                            for d in g.get("step5_evaluation", {}).get(
                                                "detailed_report", []
                                            )
                                        ]
                                    )
                                ),
                                4,
                            )
                            if g.get("step5_evaluation", {}).get("detailed_report")
                            else 0.0
                        ),
                        "input_template_skeleton": g.get("template_skeleton_used", ""),
                        "mutated_template_skeleton": g.get("step6_evolution", {}).get(
                            "mutated_template", ""
                        ),
                        "company_prompt_xml": g.get("step3_formatting", {}).get(
                            "optimized_prompt_xml", ""
                        ),
                        "reflection_summary": g.get("step6_evolution", {}).get(
                            "evolution_reflection", "N/A"
                        ),
                    }
                    for g in generations
                    if isinstance(g, dict)
                ],
            }

            # 存檔精簡透明版 JSON
            exec_json_path = f"./report_{CURRENT_STUDY}_{company_id}_EXECUTIVE.json"
            with open(exec_json_path, "w", encoding="utf-8") as f:
                json.dump(executive_data, f, indent=2, ensure_ascii=False)

            # ----------------------------------------------------
            # 2. 自動產出【嚴格依 Step 順序排版】之 Markdown 成果報告 (_SUMMARY.md)
            # ----------------------------------------------------
            md_path = f"./report_{CURRENT_STUDY}_{company_id}_SUMMARY.md"
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(
                    f"# 企業模擬全流程實證成果摘要報告 (Executive Research Report)\n\n"
                )
                f.write(
                    f"- **研究企業**: `{company_id}` | **施測問卷庫**: `{CURRENT_STUDY}`\n"
                )
                f.write(
                    f"- **系統收斂狀態**: `{'✅ 達標收斂' if best_score >= TARGET_SUCCESS_THRESHOLD else '⏳ 演化未達標'}` (目標門檻: `{TARGET_SUCCESS_THRESHOLD}`)\n"
                )
                f.write(
                    f"- **最優成果世代**: 第 `{best_gen}` 代 | **全流程最優綜合得分**: `{best_score:.4f}`\n\n"
                )

                # 💡 【全步驟平均分數總覽表】：置頂展示 Step 1、Step 3、Step 5 各階段平均表現
                f.write(
                    f"### 📊 全步驟平均指標得分總覽 (Overall Pipeline Metric Summary)\n\n"
                )
                f.write(
                    f"| 流程階段 | 階段綜合均分 | 檢索端原生均分 (RAG Native) | 生成端評核均分 (Ragas) | 階段核心特徵指標 |\n"
                )
                f.write(f"| :--- | :---: | :---: | :---: | :--- |\n")
                f.write(
                    f"| **Step 1 (實體標籤萃取)** | **`{step1.get('combined_score', 0.0):.4f}`** | "
                    f"`{step1.get('rag_native_metrics', {}).get('avg', 0.0):.4f}` | "
                    f"`{step1.get('ragas_metrics', {}).get('avg', 0.0):.4f}` | "
                    f"13 個核心運營標籤無損萃取 |\n"
                )
                f.write(
                    f"| **Step 3 (人設格式化)** | **`{step3.get('combined_score', 0.0):.4f}`** | "
                    f"N/A (物理禁用工具) | "
                    f"`{step3.get('faithfulness', 0.0):.4f}` (Faithfulness) | "
                    f"結構完整度: `{step3.get('structural_score', 0.0):.2f}` |\n"
                )
                f.write(
                    f"| **Step 5 (問卷模擬作答)** | **`{best_score:.4f}`** | "
                    f"`{best_native_avg:.4f}` | "
                    f"`{best_ragas_avg:.4f}` (F:`{best_faith_avg:.2f}` / R:`{best_rel_avg:.2f}`) | "
                    f"李克特總均分: **`{best_likert_avg:.2f}/5.0`** |\n\n"
                )

                # ==========================================
                # 一、 Step 1: 實體標籤萃取層
                # ==========================================
                f.write(
                    f"## 一、 Step 1: 企業實體標籤檢索與萃取品質 (Entity Extraction)\n\n"
                )
                f.write(
                    f"- **Step 1 階段綜合均分**: **`{step1.get('combined_score', 0.0):.4f}`**\n"
                )
                f.write(
                    f"- **檢索端 5 大原生細項全域均分**: "
                    f"Reranker: `{s1_reranker_avg:.4f}` | "
                    f"ContextRel: `{s1_context_rel_avg:.4f}` | "
                    f"Fact↔Src: `{s1_fact_src_avg:.4f}` | "
                    f"Q↔Fact: `{s1_query_fact_avg:.4f}` | "
                    f"Q↔Src: `{s1_query_src_avg:.4f}` "
                    f"(原生總均值: `{step1.get('rag_native_metrics', {}).get('avg', 0.0):.4f}`)\n"
                )
                f.write(
                    f"- **生成端 3 大 Ragas 細項全域均分**: "
                    f"Faithfulness: `{s1_faith_avg:.4f}` | "
                    f"QueryRel: `{s1_qrel_avg:.4f}` | "
                    f"TagRel: `{s1_trel_avg:.4f}` "
                    f"(生成總均值: `{step1.get('ragas_metrics', {}).get('avg', 0.0):.4f}`)\n\n"
                )
                f.write(
                    f"| 實體標籤 (Tag Key) | 綜合分 | RAG原生均分 | ContextRel | Reranker | Fact↔Src | Q↔Fact | Q↔Src | Ragas均分 | Faithfulness | QueryRel | TagRel |\n"
                )
                f.write(
                    f"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
                )

                step1_summary: dict = executive_data.get("step1_extraction_summary", {})
                tags_list: list = step1_summary.get("tags", [])
                for t in tags_list:
                    if not isinstance(t, dict):
                        continue
                    nm_dict: dict = t.get("rag_native_metrics", {})
                    rm_dict: dict = t.get("ragas_metrics", {})
                    f.write(
                        f"| `{t.get('key', '')}` | **`{t.get('composite_score', 0.0):.4f}`** | `{nm_dict.get('composite_avg', 0.0):.4f}` | "
                        f"`{nm_dict.get('context_relevance_score', 0.0):.4f}` | `{nm_dict.get('reranker_score', 0.0):.4f}` | `{nm_dict.get('fact_source_similarity', 0.0):.4f}` | "
                        f"`{nm_dict.get('query_fact_similarity', 0.0):.4f}` | `{nm_dict.get('query_source_similarity', 0.0):.4f}` | `{rm_dict.get('composite_avg', 0.0):.4f}` | "
                        f"`{rm_dict.get('faithfulness', 0.0):.4f}` | `{rm_dict.get('query_relevancy', 0.0):.4f}` | `{rm_dict.get('tag_relevancy', 0.0):.4f}` |\n"
                    )

                # 💡 【追加表格匯總行】：在表格底部提供全域平均值基準
                f.write(
                    f"| **【全域平均】** | **`{step1.get('combined_score', 0.0):.4f}`** | "
                    f"`{step1.get('rag_native_metrics', {}).get('avg', 0.0):.4f}` | `{s1_context_rel_avg:.4f}` | "
                    f"`{s1_reranker_avg:.4f}` | `{s1_fact_src_avg:.4f}` | `{s1_query_fact_avg:.4f}` | `{s1_query_src_avg:.4f}` | "
                    f"`{step1.get('ragas_metrics', {}).get('avg', 0.0):.4f}` | `{s1_faith_avg:.4f}` | `{s1_qrel_avg:.4f}` | `{s1_trel_avg:.4f}` |\n\n"
                )

                # ==========================================
                # 二、 Step 2 & 3: 提示詞草稿與人設重構
                # ==========================================
                f.write(
                    f"## 二、 Step 2 & 3: 提示詞草稿填充與人設重構 (Company Prompt XML)\n\n"
                )
                f.write(
                    f"- **Step 3 階段評核均分**: 綜合分 **`{step3.get('combined_score', 0.0):.4f}`** "
                    f"(結構完整度: `{step3.get('structural_score', 0.0):.2f}` | "
                    f"事實忠實度: `{step3.get('faithfulness', 0.0):.4f}`)\n\n"
                )
                f.write(
                    f"### 2.1 企業模擬系統提示詞全文 (Final Company Profile XML)\n\n"
                )
                f.write(
                    f"> 這是驅動 Silicon Agent 在 Step 4 作答的最高權重系統提示詞：\n\n"
                )
                f.write(f"```xml\n{final_prompt_xml}\n```\n\n")

                # ==========================================
                # 三、 Step 4 & 5: 問卷作答與評審
                # ==========================================
                f.write(
                    f"## 三、 Step 4 & 5: 問卷維度模擬作答與評審全指標 (Survey Simulation & Evaluation)\n\n"
                )
                f.write(
                    f"- **Step 5 階段評核均分**: 綜合分 **`{best_score:.4f}`** "
                    f"(檢索原生: `{best_native_avg:.4f}` | "
                    f"Ragas 生成: `{best_ragas_avg:.4f}` [Faith: `{best_faith_avg:.2f}` / Rel: `{best_rel_avg:.2f}`]) | "
                    f"李克特總均分: **`{best_likert_avg:.2f}/5.0`**\n\n"
                )
                f.write(
                    f"| 維度代號 | 維度名稱 | 李克特得分 | 綜合分 | RAG原生均分 | ContextRel | Reranker | Ragas均分 | Faithfulness | Relevancy | 作答狀態 |\n"
                )
                f.write(
                    f"| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n"
                )

                survey_dims: list = executive_data.get(
                    "survey_dimensions_evaluation", []
                )
                for dim_item in survey_dims:
                    if not isinstance(dim_item, dict):
                        continue
                    nm_dict: dict = dim_item.get("rag_native_metrics", {})
                    rm_dict: dict = dim_item.get("ragas_metrics", {})
                    sub_list: list = dim_item.get("sub_items", [])

                    ans_c = sum(
                        1
                        for s in sub_list
                        if isinstance(s, dict) and s.get("can_answer", True)
                    )
                    abs_c = sum(
                        1
                        for s in sub_list
                        if isinstance(s, dict) and not s.get("can_answer", True)
                    )
                    st_str = f"{ans_c}答" + (f" / {abs_c}拒" if abs_c > 0 else "")

                    f.write(
                        f"| `{dim_item.get('dimension_tag', '')}` | {dim_item.get('dimension_name', '')} | **{dim_item.get('likert_score', 0.0)}** | "
                        f"**`{dim_item.get('composite_score', 0.0):.4f}`** | `{nm_dict.get('composite_avg', 0.0):.4f}` | `{nm_dict.get('context_relevance_score', 0.0):.4f}` | "
                        f"`{nm_dict.get('reranker_score', 0.0):.4f}` | `{rm_dict.get('composite_avg', 0.0):.4f}` | `{rm_dict.get('faithfulness', 0.0):.4f}` | `{rm_dict.get('relevancy', 0.0):.4f}` | {st_str} |\n"
                    )

                f.write(f"\n### 3.1 子題目決策理由與獨立評審明細\n\n")
                for dim_item in survey_dims:
                    if not isinstance(dim_item, dict):
                        continue
                    f.write(
                        f"#### [{dim_item.get('dimension_tag', '')}] {dim_item.get('dimension_name', '')}\n"
                    )
                    sub_list: list = dim_item.get("sub_items", [])
                    for sub in sub_list:
                        if not isinstance(sub, dict):
                            continue
                        sub_num = sub.get("item_number", "")
                        statement = sub.get("statement", "")
                        score = sub.get("likert_score", "N/A")
                        just = sub.get("justification", "")

                        if sub.get("can_answer", True):
                            faith_val = sub.get("faithfulness")
                            rel_val = sub.get("relevancy")
                            faith_str = (
                                f"{faith_val:.4f}" if faith_val is not None else "N/A"
                            )
                            rel_str = f"{rel_val:.4f}" if rel_val is not None else "N/A"
                            f.write(
                                f"- **子題 {sub_num}** ({statement}): **評分 {score}/5** (Faithfulness: `{faith_str}` | Relevancy: `{rel_str}`)\n"
                            )
                            f.write(f"  > *事實理由*: {just}\n")
                        else:
                            f.write(
                                f"- **子題 {sub_num}** ({statement}): **[拒絕回答 - 缺乏公開揭露]**\n"
                            )
                            f.write(f"  > *拒答說明*: {just}\n")

                # ==========================================
                # 四、 Step 6: GEPA 世代演化與優化骨架
                # ==========================================
                f.write(
                    f"\n## 四、 Step 6: GEPA 世代演化與優化骨架 (Evolutionary Optimization)\n\n"
                )
                f.write(
                    f"### 4.1 全域核心產出：GEPA 最終優化之泛用骨架模板 (Final Evolved Template Skeleton)\n\n"
                )
                f.write(
                    f"> 完整保留 13 個變數佔位符，可用於批次套用至其餘 400 家企業：\n\n"
                )
                f.write(f"```text\n{final_template_skeleton}\n```\n\n")

                traj_list: list = executive_data.get("evolution_trajectory", [])
                if len(traj_list) > 1:
                    f.write(f"### 4.2 世代演化軌跡與版本歷史 (點擊展開)\n\n")
                    f.write(
                        f"| 世代 | 綜合分 | RAG原生均分 | Ragas均分 | 骨架演化反思摘要 |\n"
                    )
                    f.write(f"| :---: | :---: | :---: | :---: | :--- |\n")
                    for evo in traj_list:
                        if isinstance(evo, dict):
                            f.write(
                                f"| Gen {evo.get('generation', 0)} | **`{evo.get('composite_score', 0.0):.4f}`** | `{evo.get('rag_native_avg', 0.0):.4f}` | `{evo.get('ragas_avg', 0.0):.4f}` | {str(evo.get('reflection_summary', ''))[:80]}... |\n"
                            )

                    f.write(
                        f"\n#### 各世代骨架突變 (Mutated Skeleton) 與 Prompt 歷史\n\n"
                    )
                    for evo in traj_list:
                        if isinstance(evo, dict):
                            g_num = evo.get("generation", 0)
                            g_score = evo.get("composite_score", 0.0)
                            mutated_skel = evo.get("mutated_template_skeleton", "")
                            prompt_content = evo.get("company_prompt_xml", "")
                            refl_content = evo.get("reflection_summary", "")

                            f.write(f"<details>\n")
                            f.write(
                                f"<summary><b>📌 點擊展開：世代 {g_num} 骨架演化產物 (綜合分: {g_score:.4f})</b></summary>\n\n"
                            )
                            if refl_content and refl_content != "N/A":
                                f.write(
                                    f"> **本代反思診斷 (Reflection)**:\n> {refl_content}\n\n"
                                )
                            if mutated_skel:
                                f.write(
                                    f"**Step 6 演化突變產出之新骨架模板 (Mutated Skeleton)**:\n```text\n{mutated_skel}\n```\n\n"
                                )
                            f.write(
                                f"**本代實例化 Company Prompt XML**:\n```xml\n{prompt_content}\n```\n\n"
                            )
                            f.write(f"</details>\n\n")

            console.print(f"  📊 [全流程依序報告已生成]:")
            console.print(f"     ├─ 簡報 JSON: [cyan]{exec_json_path}[/cyan]")
            console.print(f"     └─ 簡報 Markdown: [cyan]{md_path}[/cyan]")
        except Exception as e:
            console.print(f"  ⚠️ [生成簡報專用報告異常]: {e}")

    def create_agent(
        self,
        session_id: str,
        ephemeral_system_prompt: str | None = None,
        request_overrides: dict | None = None,
        enable_tools: bool = True,  # 💡 新增工具開關：False 則物理拔除所有工具與 Guardrail
    ) -> AIAgent:
        """建立 AIAgent 原生實例，支援 enable_tools=False 物理禁用工具，杜絕誤觸 RAG"""
        self.streamer.close()

        rag_group_id = get_canonical_rag_group_id(self.current_company_id)
        target_tool_name = "mcp__grahiti_rag_mcp__search_memory_facts"

        target_company = (
            self.current_company_id.split("_")[0].strip()
            if self.current_company_id
            else "the target company"
        )

        # 💡 若啟用工具才附加 RAG 規則；禁用工具時完全不提及 RAG
        if enable_tools:
            rag_guardrail = f"""
=== 🚨 RAG TOOL CALLING & CLOSED-WORLD GROUNDING DIRECTIVES 🚨 ===
1. STRICT CLOSED-WORLD FACTUALITY:
   - Treat the RAG memory database as a strictly closed universe.
   - Zero Parametric Injection: Strictly PROHIBITED from using pre-trained memory, prior knowledge, or real-world assumptions. State ONLY facts explicitly present in retrieved data.
   - Strict Textual Entailment: Every statement, entity, attribute, number, or relationship must be directly deducible from retrieved facts. Never extrapolate, complete, or introduce unmentioned items from memory.
   - Lexical & Entity Fidelity: Retain exact naming and terminology from facts. Do NOT augment or append unretrieved symbols or suffixes.

2. RAG DIAGNOSTIC METRICS INTERPRETATION & KEY CONSTRAINTS:
   - Mandatory Score Constraint: Use `edge_reranker_scores`, `node_reranker_scores`, `episode_reranker_scores`, and the server-provided `context_relevance_score` ONLY as approximate diagnostic references.
   
   - Metric Meanings (Diagnostic Signals):
     * `context_relevance_score` (Macro Relevance): Measures overall alignment of the entire retrieved context pool with your query.
     * `edge_reranker_scores`: Relevance between your query and the specific factual relationship or action.
     * `node_reranker_scores`: Relevance between your query and the specific entities mentioned.
     * `episode_reranker_scores`: Relevance between your query and the source paragraph.

   - Context Relevance Re-query Gate:
     * If the returned `context_relevance_score` is BELOW 0.5 (< 0.5), it signifies that the retrieved context as a whole is off-target or noisy. You MUST refine your query terms (e.g. switch keywords, rephrase the semantic angle) and execute a follow-up search before concluding.
     * If `context_relevance_score` >= 0.5 and the substantive facts satisfy the requirement, conclude your retrieval.

   - Factual Sufficiency Overrides Metrics: If the retrieved fact text already clearly and directly satisfies the requirement, CONCLUDE immediately. Do NOT trigger redundant re-queries merely because a score is low.

3. DISCOURSE STANDARDS:
   - Strict Objective Third-Person: All statements must be framed strictly in the third person ("The Company", natural company name). Prohibit any first-person ("We", "Our") or second-person framing.
   - No Boilerplate or Filler: Avoid generic promotional rhetoric. State only the retrieved information.
   - Zero Meta-Statements: Never output introductory preambles or meta-commentary. Begin directly with substantive facts.
   - No bullet points or lists.

4. TOOL USAGE RULES:
   - You MUST ONLY use `{target_tool_name}`.
   - Mandatory parameters:
     * `group_ids`: ["{rag_group_id}"]
     * `search_strategy`: "cross_encoder"
     * `limit`: 10 (Strictly fix to 10 facts per tool call; do NOT request more or fewer)
   - Keep `threshold` (0.45) and `clean` (true) at their server default values; do NOT specify them in tool calls.
   - Natural Query Formats: Use the natural English company name in search queries. NEVER put database IDs ('{rag_group_id}'), tool names, prompt instructions, or template clauses in the query parameter.
   - If initial facts lack core details, execute separate follow-up tool calls rather than concatenating topics.
"""

            final_system_prompt = (
                (ephemeral_system_prompt + "\n\n" + rag_guardrail)
                if ephemeral_system_prompt
                else rag_guardrail
            )
        else:
            final_system_prompt = ephemeral_system_prompt

        agent = AIAgent(
            model=self.model,
            platform="cli",
            quiet_mode=True,
            tool_start_callback=self.streamer.on_tool_start,
            tool_progress_callback=self.streamer.on_tool_progress,
            tool_complete_callback=self.streamer.on_tool_complete,
            stream_delta_callback=self.streamer.on_token,
            reasoning_callback=self.streamer.on_reasoning,
            skip_context_files=False,
            skip_memory=True,
            session_db=self.db,
            session_id=session_id,
            parent_session_id=None,
            ephemeral_system_prompt=final_system_prompt,
            request_overrides=request_overrides,
        )

        # 💡 【物理隔離】：若 enable_tools=False，清空 agent.tools，API 請求完全不帶 tools 定義！
        if not enable_tools:
            agent.tools = []
        elif hasattr(agent, "tools") and isinstance(agent.tools, list):
            agent.tools = [
                t
                for t in agent.tools
                if getattr(t, "name", None) == target_tool_name
                or target_tool_name in str(getattr(t, "name", ""))
            ]

        return agent

    def ask(self, prompt: str) -> str:
        """直接向 agent 發送 prompt，並返回最終生成結果"""
        self.streamer.last_tool_results = []
        res = self.agent.run_conversation(user_message=prompt)
        gen_text = res["final_response"].strip()
        self.streamer.close()
        return gen_text

    def prompt_continue(self, step_name: str) -> bool:
        """在步驟結束後暫停，提示使用者按鍵確認"""
        self.streamer.close()
        self.streamer.console.print(
            f"\n[bold cyan]⏳ {step_name} 執行完成。[/bold cyan]"
        )

        while True:
            choice = (
                input(
                    "👉 輸入 'y' 或直接按 [Enter] 繼續下一步，輸入 'n' 終止並存檔退出: "
                )
                .strip()
                .lower()
            )
            if choice in ["y", "yes", ""]:
                return True
            elif choice in ["n", "no"]:
                self.streamer.console.print(
                    "[bold red]🛑 使用者手動中斷管線。[/bold red]\n"
                )
                return False
            else:
                self.streamer.console.print(
                    "[bold yellow]⚠️ 輸入無效，請輸入 y (繼續) 或 n (退出)。[/bold yellow]"
                )

    def run_step1_retrieval(
        self, company_id: str
    ) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
        """Step 1: 13 標籤源頭精準檢索 (Server 端 clean/threshold 預設，事實 100% 原位綁定)"""
        console.print(
            f"\n[bold yellow]=== [Step 1] 13 大實體標籤逐項源頭檢索與綁定：{company_id} ===[/bold yellow]"
        )
        rag_group_id = get_canonical_rag_group_id(company_id)
        raw_ticker = company_id.split("_")[0].strip()

        entities = {}
        tag_rag_map = {}
        total_tags = len(ENTITY_TAGS)

        for idx, (k, tag_label) in enumerate(ENTITY_TAGS.items(), 1):
            session_id = f"{company_id}_step1_{k}"
            self.streamer.last_tool_results = []

            # 💡 Step 1 專屬抽槽角色與純值守則 (不污染其他步驟)
            step1_system_prompt = f"""Role: Objective Corporate Data Extraction & Intelligence Agent for Silicon Sampling.
Template Slot-Filling Directives:
- Target Slot Completion: You are extracting data to complete specific placeholders in a corporate profile template.
- Value-Only Output: When tasked to complete a template sentence slot (e.g. 【{{{k}}}】), output ONLY the substantive factual value that belongs INSIDE the brackets. Strictly PROHIBITED from repeating the outer sentence frame.
- Noun Slots vs Disclosure Slots: For naming and entity slots (e.g. company name, operating segments), output the clean entity name directly (do NOT write "X is a company"). For disclosures, metrics, and risks, provide concise, self-contained factual statements with necessary operational context.
"""
            agent = self.create_agent(
                session_id=session_id,
                ephemeral_system_prompt=step1_system_prompt,
                enable_tools=True,
            )

            prompt = f"""Target Company Identifier: {raw_ticker}
Target Sentence Slot: "{tag_label}"
Slot Key: 【{{{k}}}】

Retrieval Protocol:
- Condition A (Single Topic): If '{k}' has a single cohesive focus, execute a single direct natural English query.
- Condition B (Multi-Domain Scope): If '{k}' covers multiple distinct domains (e.g. risks across supply chain, currency, and regulatory areas), execute separate, individual tool calls. Strictly PROHIBITED from using 'including' or commas to string multiple domains into one long query!
- Condition C (Substantive Gaps): If initial results lack core factual details, execute a refined follow-up tool call.

Synthesis & Slot-Fitting Constraints:
1. Target Slot Completion: Output the precise factual text that seamlessly and grammatically completes the placeholder 【{{{k}}}】 in the Target Sentence Slot above.
2. Noun Slots vs Disclosure Slots:
   - For naming and entity slots, output the clean entity name directly (do NOT write "X is a company").
   - For disclosures, metrics, and risk factors, provide concise, self-contained factual statements with their necessary operational context.
3. Slot Value Only: Output ONLY the substantive factual value to be placed inside the brackets 【{{{k}}}】 without repeating words from the surrounding sentence slot.
"""

            console.print(
                f"\n   🔍 [標籤檢索 {idx:02d}/{total_tags}] 正在檢索: [bold]{tag_label}[/bold]"
            )
            res = agent.run_conversation(user_message=prompt)
            gen_text = res["final_response"].strip()
            self.streamer.close()

            # 💡 提取當題事實、出處與原始數值物件 (解構 4 個變數)
            tag_ctx, tag_src, raw_items, cr_score = (
                extract_facts_and_sources_from_raw_results(
                    self.streamer.last_tool_results, threshold=0.45
                )
            )

            # 💡 嚴格過濾工具名稱雜訊 (封殺 grahiti, search_memory_facts, mcp__)
            def is_valid_rag_query(q_str: str) -> bool:
                if not q_str or not isinstance(q_str, str):
                    return False
                q_lower = q_str.lower().strip()
                invalid_markers = [
                    "mcp__",
                    "search_memory_facts",
                    "grahiti",
                    "graphiti",
                    "call tool",
                ]
                return (
                    not any(m in q_lower for m in invalid_markers)
                    and len(q_lower.split()) >= 2
                )

            # 收集當次所有合法發起的真實 Query
            real_queries = []
            for r in self.streamer.last_tool_results:
                q = str(r.get("query", "")).strip() if isinstance(r, dict) else ""
                if is_valid_rag_query(q) and q not in real_queries:
                    real_queries.append(q)

            if not real_queries and raw_items:
                for item in raw_items:
                    q = str(item.get("query", "")).strip()
                    if is_valid_rag_query(q) and q not in real_queries:
                        real_queries.append(q)

            # 備援時剝離 【{...}】 佔位符外殼
            clean_tag_topic = re.sub(r"【.*?】", "", tag_label).strip()
            if not real_queries:
                real_queries.append(f"{raw_ticker} {clean_tag_topic}")

            actual_query = real_queries[0]

            entities[k] = gen_text
            tag_rag_map[k] = {
                "query": actual_query,
                "queries": real_queries,
                "contexts": tag_ctx,
                "sources": tag_src,
                "raw_items": raw_items,
                "context_relevance_score": cr_score,
            }

        return entities, tag_rag_map

    def run_step2_fill(
        self,
        company_id: str,
        entities: Dict[str, str],
        current_template: str,
        pre_established_prompt: str | None = None,
    ) -> str:
        """Step 2: 純字串骨架填充"""
        console.print(
            f"\n[bold yellow]=== [Step 2] 填充 COMPANY_PROMPT_TEMPLATE 骨架 ===[/bold yellow]"
        )
        if pre_established_prompt:
            console.print(
                f"  💾 載入指定測試之 Step 2 Company Prompt 初稿 ({company_id})..."
            )
            return pre_established_prompt
        elif isinstance(entities, dict):
            return current_template.format(**entities)
        else:
            return str(entities)

    def run_step3_format(
        self, company_id: str, filled_prompt: str, gen: int
    ) -> Tuple[str, Dict[str, float]]:
        """Step 3: Formatter 優化層 —— 評估結構完整性與純事實維度之官方標準 Faithfulness"""
        console.print(
            f"\n[bold yellow]=== [Step 3] Formatter 格式化與人設保真評核 (世代 {gen}) ===[/bold yellow]"
        )
        session_id = f"{company_id}_step3_format_gen{gen}"

        # 💡 物理禁用工具，確保格式化過程 100% 不接觸 RAG
        agent = self.create_agent(
            session_id=session_id,
            ephemeral_system_prompt=self.formatter_instruction,
            enable_tools=False,
        )

        input_prompt = f"Please optimize and format the following filled corporate draft into the structured XML profile:\n{filled_prompt}"

        history = self.db.get_messages_as_conversation(session_id)
        result = agent.run_conversation(
            user_message=input_prompt, conversation_history=history
        )
        optimized_prompt = result["final_response"]
        self.streamer.close()

        # 💡 1. 結構完整性檢驗 (100% 對齊原始 13 實體標籤名稱)
        required_tags = [
            "simulated_corporate_profile",
            "agent_role",
            "company",
            "business_segment",
            "market_segment",
            "product_or_service",
            "core_technology_or_platform",
            "financial_metric",
            "rd_expense",
            "capex",
            "opex",
            "supply_chain_partner",
            "cooperation_scope",
            "strategic_initiative",
            "risk_factor",
            "simulation_guidelines",
        ]
        present_tags = sum(
            1
            for tag in required_tags
            if f"<{tag}>" in optimized_prompt and f"</{tag}>" in optimized_prompt
        )
        structural_score = present_tags / len(required_tags)

        # 💡 2. 剔除 <agent_role> 與 <simulation_guidelines> 指令層，只保留純事實維度進行忠實度評估
        factual_profile_text = re.sub(
            r"<agent_role>[\s\S]*?</agent_role>", "", optimized_prompt
        )
        factual_profile_text = re.sub(
            r"<simulation_guidelines>[\s\S]*?</simulation_guidelines>",
            "",
            factual_profile_text,
        ).strip()

        async def eval_step3_faithfulness_async():
            # 直接複用 input_prompt，拿 Step 2 草稿當事實依據比對純事實標籤
            val = await safe_retry_ascore(
                scorer_faithfulness,
                {
                    "user_input": input_prompt,
                    "response": factual_profile_text,
                    "retrieved_contexts": [filled_prompt],
                },
                max_retries=5,
                retry_delay=3.0,
            )
            return val

        try:
            loop = asyncio.get_event_loop()
            faithfulness = (
                loop.run_until_complete(eval_step3_faithfulness_async())
                if loop.is_running()
                else asyncio.run(eval_step3_faithfulness_async())
            )
        except Exception:
            faithfulness = asyncio.run(eval_step3_faithfulness_async())

        # 綜合得分：結構完整性 (40%) + 官方標準忠實度 Faithfulness (60%)
        step3_score = (structural_score * 0.4) + (faithfulness * 0.6)

        console.print(
            f"  📊 Step 3 評估完成 | 綜合得分: [bold cyan]{step3_score:.4f}[/bold cyan] "
            f"(結構完整度: {structural_score:.2f} | Faithfulness: {faithfulness:.4f})"
        )

        # 💡 回傳型別對齊 Tuple[str, Dict[str, float]]
        step3_metrics = {
            "structural_score": structural_score,
            "faithfulness": faithfulness,
            "combined_score": step3_score,
        }
        return optimized_prompt, step3_metrics

    def run_step4_simulation(
        self,
        company_id: str,
        optimized_prompt: str,
        questionnaire: Dict[str, Dict[str, Any]],
        gen: int,
        batch_mode: bool = BATCH_MODE,  # 💡 雙模式開關：True 為整批一次作答，False 為逐題獨立作答
    ) -> List[Dict[str, Any]]:
        """Step 4: 問卷模擬答題層 —— 支援【整批一次作答】與【逐題獨立作答】雙模式"""
        mode_str = "整批一次作答" if batch_mode else "逐題獨立作答"
        console.print(
            f"\n[bold yellow]=== [Step 4] 啟動 Silicon Agent 回答問卷 (模式: {mode_str}) ===[/bold yellow]"
        )
        sim_results = []
        rag_group_id = get_canonical_rag_group_id(company_id)
        raw_ticker = company_id.split("_")[0].strip()

        # 遍歷各問卷維度 (dim_tag, dim_data)
        for idx, (dim_tag, dim_data) in enumerate(questionnaire.items(), 1):
            session_id = f"{company_id}_step4_sim_gen{gen}_{dim_tag}"
            dim_name = dim_data.get("dimension_name", dim_tag)
            dim_desc = str(dim_data.get("description", "")).strip()
            items_dict = dim_data.get("items", {})

            # 組裝條列子題目文字
            items_text = "\n".join(
                [f"{num}. {stmt}" for num, stmt in items_dict.items()]
            )

            # ----------------------------------------------------
            # 階段 1：發起當題專屬 RAG 檢索 (啟用工具)
            # ----------------------------------------------------
            self.streamer.last_tool_results = []
            retrieval_system_prompt = f"""{optimized_prompt}

Role: Retrieval Specialist for the company profiled above.
Goal: Use the corporate profile above as operational context to formulate targeted search queries for the assigned survey items. Ground queries in the company's documented operational reality rather than abstract survey terminology.
"""
            retrieval_agent = self.create_agent(
                session_id=f"{session_id}_ret",
                ephemeral_system_prompt=retrieval_system_prompt,
                enable_tools=True,
            )
            rag_query_instruction = f"""Target Company Identifier: {raw_ticker}
Target Dimension: {dim_tag} ({dim_name})
Dimension Objective: {dim_desc}

Survey Items:
{items_text}

Task:
Formulate targeted natural English search queries grounded in the company's profile to retrieve factual disclosures covering the survey items above.
Call `mcp__grahiti_rag_mcp__search_memory_facts` with:
- `group_ids`: ['{rag_group_id}']
- `search_strategy`: 'cross_encoder'
"""
            retrieval_agent.run_conversation(user_message=rag_query_instruction)
            self.streamer.close()

            # ----------------------------------------------------
            # 階段 2：Python 物理清洗事實
            # ----------------------------------------------------
            item_contexts, item_reference, raw_items, cr_score = (
                extract_facts_and_sources_from_raw_results(
                    self.streamer.last_tool_results, threshold=0.45
                )
            )
            clean_facts_text = format_cleaned_rag_for_llm(raw_items)

            # ----------------------------------------------------
            # 階段 3：答題 Agent (依 batch_mode 決定整批還是逐題)
            # ----------------------------------------------------
            scoring_system_prompt = f"""{optimized_prompt}

=== 🚨 STRICT CLOSED-WORLD SURVEY SCORING DIRECTIVES 🚨 ===
Role: Objective Corporate Decision Simulator for Questionnaire Assessment.
1. Strict Closed-World Evaluation: Your Likert ratings and justifications must be grounded EXCLUSIVELY in the enterprise profile above and the verified facts provided in the user prompt.
2. ABSTENTION & REFUSAL PROTOCOL:
   - If the verified factual evidence contains ZERO or completely insufficient disclosures to assess a specific sub-item, you are REQUIRED to decline to answer: set `can_answer: false` and `likert_score: 0`.
   - In `justification`, concisely explain that public filings do not disclose sufficient evidence to evaluate this specific operational item.
   - Strictly PROHIBITED from guessing, hallucinating, or forcing a 1-5 score when empirical evidence is absent.
3. Output strictly according to the structured schema.
"""

            item_scores_list = []
            dim_avg = 3.0

            # 💡 【模式 A：整批一次作答】(所有子題打包丟給 Agent 一次輸出)
            if batch_mode:
                scoring_agent = self.create_agent(
                    session_id=f"{session_id}_ans",
                    ephemeral_system_prompt=scoring_system_prompt,
                    request_overrides=OVERRIDE_SURVEY_RESPONSE,
                    enable_tools=False,
                )

                answering_prompt = f"""Target Survey Dimension: [{dim_tag}] {dim_name}
Dimension Objective: {dim_desc}

Sub-items to Evaluate Simultaneously:
{items_text}

Verified Factual Evidence:
{clean_facts_text}

Task:
Evaluate ALL sub-items listed above simultaneously against the verified factual evidence and corporate profile.
Output a single structured JSON containing the evaluation for every sub-item.
"""
                history = self.db.get_messages_as_conversation(f"{session_id}_ans")
                result = scoring_agent.run_conversation(
                    user_message=answering_prompt, conversation_history=history
                )
                raw_text = result["final_response"]
                self.streamer.close()

                parsed = safe_parse_json(raw_text)
                if isinstance(parsed, dict):
                    dim_avg = float(parsed.get("dimension_avg_score", 3.0))
                    item_scores_list = parsed.get("item_scores", [])

            # 💡 【模式 B：逐題獨立作答】(子題目一題一題丟給 Agent 作答)
            else:
                for sub_num, sub_stmt in items_dict.items():
                    sub_session = f"{session_id}_ans_item{sub_num}"
                    scoring_agent = self.create_agent(
                        session_id=sub_session,
                        ephemeral_system_prompt=scoring_system_prompt,
                        request_overrides=OVERRIDE_SURVEY_RESPONSE,
                        enable_tools=False,
                    )

                    single_answering_prompt = f"""Target Survey Dimension: [{dim_tag}] {dim_name}
Dimension Objective: {dim_desc}

Single Sub-item to Evaluate:
{sub_num}. {sub_stmt}

Verified Factual Evidence:
{clean_facts_text}

Task:
Evaluate this specific sub-item strictly against the verified factual evidence and corporate profile.
Output the structured JSON response for this single item.
"""
                    history = self.db.get_messages_as_conversation(sub_session)
                    result = scoring_agent.run_conversation(
                        user_message=single_answering_prompt,
                        conversation_history=history,
                    )
                    raw_text = result["final_response"]
                    self.streamer.close()

                    parsed = safe_parse_json(raw_text)
                    if isinstance(parsed, dict):
                        sub_items = parsed.get("item_scores", [])
                        if sub_items:
                            item_scores_list.append(sub_items[0])

                # 逐題模式下計算有效作答的維度平均分
                valid_scores = [
                    s.get("likert_score", 0.0)
                    for s in item_scores_list
                    if s.get("can_answer", True) and s.get("likert_score", 0.0) > 0
                ]
                dim_avg = float(np.mean(valid_scores)) if valid_scores else 0.0

            # ----------------------------------------------------
            # 階段 4：組裝對外標準格式 (兩種模式產出結構 100% 同構)
            # ----------------------------------------------------
            item_details_text = ""
            for item_obj in item_scores_list:
                num = item_obj.get("item_number", "")
                sc = item_obj.get("likert_score", 3.0)
                just = item_obj.get("justification", "")
                can_ans = item_obj.get("can_answer", True)
                status_lbl = f"[評分 {sc}/5]" if can_ans and sc > 0 else "[拒答]"
                item_details_text += f"  - 子項目 {num}: {status_lbl} 理由: {just}\n"

            eval_payload = f"[維度標籤]: {dim_tag}\n[維度平均分]: {dim_avg}\n[各子項目獨立評分與事實理由]:\n{item_details_text}"

            sim_results.append(
                {
                    "dimension_tag": dim_tag,
                    "dimension_name": dim_name,
                    "items_dict": items_dict,
                    "likert_score": dim_avg,
                    "item_scores": item_scores_list,
                    "justification": item_details_text,
                    "eval_payload": eval_payload,
                    "answer": eval_payload,
                    "item_retrieved_contexts": item_contexts,
                    "item_provenance_sources": item_reference,
                    "raw_items": raw_items,
                    "context_relevance_score": cr_score,
                    "q_idx": idx,
                }
            )

        return sim_results

    def run_step5_quant_evaluation(
        self, company_id: str, sim_results: List[Dict[str, Any]]
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """Step 5: 雙軌量化評估 —— 字典直取子題題幹 (零正則) + RAG 原生 5 指標 + Ragas 2 指標"""
        console.print(
            f"\n[bold yellow]=== [Step 5] 雙軌量化評核 (字典精準取題，子題獨立打分) ===[/bold yellow]"
        )
        total_scores = []
        likert_scores = []
        detailed_report = []
        total_items = len(sim_results)

        async def run_step5_all_questions_async():
            for idx_item, item in enumerate(sim_results, 1):
                dim_tag = item["dimension_tag"]
                dim_name = item.get("dimension_name", dim_tag)
                items_dict = item.get("items_dict", {})  # 💡 直接拿到該維度的子題目字典
                eval_payload = item["eval_payload"]
                score_val = item["likert_score"]
                likert_scores.append(score_val)
                idx = item["q_idx"]

                q_contexts = item["item_retrieved_contexts"]
                q_raw_items = item.get("raw_items", [])
                q_cr_score = item.get("context_relevance_score", 0.0)
                item_scores_list = item.get("item_scores", [])

                console.print(
                    f"\n   📌 [維度 {idx_item}/{total_items}] 正在評核: [bold]{dim_tag} ({dim_name})[/bold] (共 {len(item_scores_list)} 道子題)"
                )

                # 💡 1. 檢索器原生 5 大指標計算 (包含 Server 端 context_relevance_score)
                rag_native_metrics = compute_rag_native_metrics(
                    q_raw_items, context_relevance_score=q_cr_score
                )
                console.print(
                    f"      ├─ [RAG 原生 5 指標] Reranker: {rag_native_metrics['reranker_score']:.4f} | "
                    f"Fact↔Source: {rag_native_metrics['fact_source_similarity']:.4f} | "
                    f"Query↔Source: {rag_native_metrics['query_source_similarity']:.4f} | "
                    f"Query↔Fact: {rag_native_metrics['query_fact_similarity']:.4f} | "
                    f"ContextRel: {rag_native_metrics['context_relevance_score']:.4f}"
                )

                clean_ctx = [c.strip() for c in q_contexts if c and c.strip()]

                # 💡 2. 【子題目逐題獨立打分】：過濾拒答題目，不納入語意評估與均分計算！
                sub_eval_results = []
                for sub in item_scores_list:
                    sub_num = sub.get("item_number", "")
                    sub_score = sub.get("likert_score", 0.0)
                    sub_just = str(sub.get("justification", "")).strip()
                    can_answer = sub.get("can_answer", True)

                    sub_key = int(sub_num) if str(sub_num).isdigit() else sub_num
                    sub_query = items_dict.get(
                        sub_key, str(sub.get("statement", f"{dim_tag} Item {sub_num}"))
                    )

                    # 💡 【核心拒答過濾】：若 Agent 標記無法回答，直接略過 Ragas 評估，不計入指標均分！
                    if not can_answer or sub_score <= 0:
                        console.print(
                            f"      │  ├─ 子題 [{sub_num}] 拒絕回答 (資料不足，略過語意評估，不計入均分)"
                        )
                        sub_eval_results.append(
                            {
                                "item_number": sub_num,
                                "statement": sub_query,
                                "can_answer": False,
                                "likert_score": None,
                                "justification": sub_just,
                                "faithfulness": None,
                                "relevancy": None,
                                "score": None,
                                "status": "abstained",
                            }
                        )
                        continue

                    # (1) Faithfulness: 該子題理由 ↔ 檢索事實
                    if not clean_ctx:
                        sub_faith = 0.0
                    else:
                        sub_faith = await safe_retry_ascore(
                            scorer_faithfulness,
                            {
                                "user_input": sub_query,
                                "response": sub_just,
                                "retrieved_contexts": clean_ctx,
                            },
                        )

                    # (2) Response Relevancy: 該子題題幹 ↔ 該子題理由
                    sub_rel = await safe_retry_ascore(
                        scorer_relevancy,
                        {"user_input": sub_query, "response": sub_just},
                    )

                    sub_avg = (sub_faith + sub_rel) / 2.0
                    sub_eval_results.append(
                        {
                            "item_number": sub_num,
                            "statement": sub_query,
                            "can_answer": True,
                            "likert_score": sub_score,
                            "justification": sub_just,
                            "faithfulness": sub_faith,
                            "relevancy": sub_rel,
                            "score": sub_avg,
                            "status": "evaluated",
                        }
                    )

                    console.print(
                        f"      │  ├─ 子題 [{sub_num}] ({sub_query[:25]}...): 評分 {sub_score}/5 | "
                        f"Faithfulness: {sub_faith:.4f} | Relevancy: {sub_rel:.4f} (綜合: {sub_avg:.4f})"
                    )

                # 💡 只針對「有實質作答的子題目」計算 Ragas 與李克特均分
                answered_evals = [s for s in sub_eval_results if s["can_answer"]]
                if answered_evals:
                    dim_faith_avg = float(
                        np.mean([s["faithfulness"] for s in answered_evals])
                    )
                    dim_rel_avg = float(
                        np.mean([s["relevancy"] for s in answered_evals])
                    )
                    dim_ragas_avg = float(np.mean([s["score"] for s in answered_evals]))
                    valid_likert_avg = float(
                        np.mean([s["likert_score"] for s in answered_evals])
                    )
                    likert_scores.append(valid_likert_avg)
                else:
                    dim_faith_avg, dim_rel_avg, dim_ragas_avg = 0.0, 0.0, 0.0

                combined_score = (rag_native_metrics["avg"] + dim_ragas_avg) / 2.0
                total_scores.append(combined_score)

                console.print(
                    f"      └─ [維度 {dim_tag} 總結算] 綜合得分: [bold cyan]{combined_score:.4f}[/bold cyan] "
                    f"(有效子題均分: Ragas {dim_ragas_avg:.4f} [F:{dim_faith_avg:.2f} R:{dim_rel_avg:.2f}] | 原生: {rag_native_metrics['avg']:.2f})"
                )

                detailed_report.append(
                    {
                        "dimension_tag": dim_tag,
                        "dimension_name": dim_name,
                        "dimension_avg_score": score_val,
                        "sub_items_evaluation": sub_eval_results,
                        "rag_native_metrics": rag_native_metrics,
                        "ragas_metrics": {
                            "faithfulness": dim_faith_avg,
                            "relevancy": dim_rel_avg,
                            "avg": dim_ragas_avg,
                        },
                        "combined_score": combined_score,
                        "q_idx": idx,
                        "retrieved_contexts_used": q_contexts,
                    }
                )

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import nest_asyncio

                nest_asyncio.apply()
                loop.run_until_complete(run_step5_all_questions_async())
            else:
                loop.run_until_complete(run_step5_all_questions_async())
        except Exception:
            asyncio.run(run_step5_all_questions_async())

        avg_ragas_final = float(np.mean(total_scores)) if total_scores else 0.0
        avg_likert_final = float(np.mean(likert_scores)) if likert_scores else 0.0

        console.print(
            f"\n  📊 [Step 5 評估完成] 綜合均分: [bold green]{avg_ragas_final:.4f}[/bold green] | 李克特總均分: [bold yellow]{avg_likert_final:.2f}/5.0[/bold yellow]"
        )
        return avg_ragas_final, detailed_report

    def run_step6_gepa_evolution(
        self,
        company_id: str,
        current_template: str,
        detailed_report: List[Dict[str, Any]],
        gen: int,
    ) -> Tuple[str, str]:
        """Step 6: 骨架反思優化 —— 輸出英文反思診斷敘述 + 原生結構化骨架重構"""
        console.print(
            f"\n[bold yellow]=== [Step 6] 呼叫反思 Agent 進行骨架演化與因果診斷 (世代 {gen}) ===[/bold yellow]"
        )
        session_id = f"{company_id}_step6_refine_gen{gen}"

        failures = [
            item
            for item in detailed_report
            if item["combined_score"] < TARGET_SUCCESS_THRESHOLD
        ]
        if not failures:
            failures = sorted(detailed_report, key=lambda x: x["combined_score"])[:3]

        feedback_notes = ""
        for item in failures:
            tag = item.get("dimension_tag", f"Q{item['q_idx']}")
            dim_score = item.get("dimension_avg_score", "N/A")

            sub_items_detail = ""
            for sub in item.get("sub_items_evaluation", []):
                sub_num = sub.get("item_number", "")
                sub_sc = sub.get("likert_score", "")
                sub_just = str(sub.get("justification", ""))[:90]
                sub_items_detail += f"    • Sub-item {sub_num}: [Score: {sub_sc}/5] Justification: {sub_just}...\n"

            feedback_notes += (
                f"- [Dimension: {tag}] Average Score: {dim_score}\n"
                f"  Sub-item Details:\n{sub_items_detail}"
                f"  Ragas Score: {item['ragas_metrics']['avg']:.4f} | RAG Native: {item['rag_native_metrics']['avg']:.4f}\n"
            )

        # 💡 【核心約束】：在 System Prompt 鎖死純英文與反思任務
        refiner_system_prompt = """Role: Evolutionary Prompt Skeleton Optimizer (GEPA).
Goal: Diagnose deficiencies in the current template and evolve it into a higher-fidelity prompt skeleton.

CRITICAL LANGUAGE CONSTRAINT:
- ALL outputs (both the evolution reflection and the template skeleton) MUST be written strictly in professional ENGLISH.
- Strictly PROHIBITED from using Chinese or any non-English language.

Mandatory Directives:
1. Diagnosis & Rationale: In `evolution_reflection`, thoroughly analyze what the previous template lacked based on the failure diagnostic notes, and explain how the new template addresses those weaknesses.
2. Placeholder Integrity: In `optimized_template`, you MUST 100% preserve all 13 variable placeholders verbatim:
   {company}, {business_segment}, {market_segment}, {product_or_service}, {core_technology_or_platform}, {financial_metric}, {rd_expense}, {capex}, {opex}, {supply_chain_partner}, {cooperation_scope}, {strategic_initiative}, {risk_factor}.
3. Generality: Do NOT hardcode specific corporate names, products, or numbers into the skeleton. Output an abstract, generalizable template that applies across any firm.
4. Negative Constraints: Strictly PROHIBITED from outputting Markdown headers (e.g. # COMPANY_PROMPT_TEMPLATE), Markdown tables, or commentary outside the JSON fields.
"""

        refiner_agent = self.create_agent(
            session_id=session_id,
            ephemeral_system_prompt=refiner_system_prompt,
            request_overrides=OVERRIDE_REFINED_SKELETON,
            enable_tools=False,
        )

        refine_instruction = f"""Current Template Skeleton:
{current_template}

Diagnostic Failure Reflections (Symbolic Gradient):
{feedback_notes}

Task:
Provide your diagnostic evolution reflection and output the optimized, generalizable template skeleton strictly in English.
"""
        tag_history = self.db.get_messages_as_conversation(session_id)
        result = refiner_agent.run_conversation(
            user_message=refine_instruction, conversation_history=tag_history
        )
        self.streamer.close()

        parsed = safe_parse_json(result["final_response"])
        if isinstance(parsed, dict):
            mutated_template = str(parsed.get("optimized_template", "")).strip()
            reflection_text = str(parsed.get("evolution_reflection", "")).strip()
        else:
            mutated_template = current_template
            reflection_text = "No structured reflection returned."

        required_placeholders = [
            "company",
            "business_segment",
            "market_segment",
            "product_or_service",
            "core_technology_or_platform",
            "financial_metric",
            "rd_expense",
            "capex",
            "opex",
            "supply_chain_partner",
            "cooperation_scope",
            "strategic_initiative",
            "risk_factor",
        ]

        missing_keys = [
            p for p in required_placeholders if f"{{{p}}}" not in mutated_template
        ]
        if missing_keys:
            console.print(
                f"  [bold yellow]⚠️ [Step 6 門禁警告] 遺漏佔位符: {missing_keys}，自動還原當前骨架。[/bold yellow]"
            )
            return current_template, reflection_text

        console.print(
            f"\n  🧠 [GEPA 英文反思診斷 (世代 {gen})]:\n[dim]{reflection_text}[/dim]"
        )
        console.print(
            "  ✅ [Step 6 門禁通過] 重構後的骨架已通過 13 個佔位符完整性校驗！"
        )
        return mutated_template, reflection_text

    def execute_pipeline(
        self,
        company_id: str,
        questionnaire: Dict[str, Dict[str, Any]],
        max_generations: int = 3,
        pre_established_prompt: str | None = None,
    ) -> Dict[str, Any]:
        """管線調度核心 —— 嚴格落實學術防作弊門禁、同源接續演化與跨源骨架繼承"""
        self.current_company_id = company_id
        company_report = {
            "company_id": company_id,
            "step1_retrieval": {},
            "step2_baseline": {},
            "step3_formatting": {},
            "generations": [],
            "final_experimental_summary": {},
            "pipeline_interrupted_manually": False,
        }

        # ----------------------------------------------------
        # 1. 預設 Prompt 測試模式 (直接直奔 Step 4 與 Step 5)
        # ----------------------------------------------------
        if pre_established_prompt:
            console.print(
                f"\n[bold green]💾 偵測到預設 Company Prompt ({company_id})，直接作為系統提示詞直奔 Step 4 模擬答題...[/bold green]"
            )
            company_report["step1_retrieval"] = {
                "status": "skipped_due_to_pre_established_prompt"
            }
            company_report["step2_baseline"] = {
                "filled_prompt_draft": pre_established_prompt,
                "status": "skipped_due_to_pre_established_prompt",
            }

            sim_results = self.run_step4_simulation(
                company_id, pre_established_prompt, questionnaire, gen=0
            )

            if not self.prompt_continue("Step 4 (Silicon Agent 模擬問卷答題)"):
                company_report["pipeline_interrupted_manually"] = True
                self.save_checkpoint(
                    company_report, company_id, suffix="PRE_ESTABLISHED"
                )
                return company_report

            step5_avg, detailed_report = self.run_step5_quant_evaluation(
                company_id, sim_results
            )
            console.print(f"  📊 Step 5 綜合評估分數: {step5_avg:.4f}")

            gen_data = {
                "generation_index": 0,
                "template_skeleton_used": "Pre-established Prompt Direct Test",
                "step3_formatting": {"status": "skipped_due_to_pre_established_prompt"},
                "step4_simulation": sim_results,
                "step5_evaluation": {
                    "avg_score": step5_avg,
                    "detailed_report": detailed_report,
                },
                "step6_evolution": {
                    "triggered": False,
                    "status": "completed_pre_established_test",
                },
            }
            company_report["generations"].append(gen_data)
            company_report["final_experimental_summary"] = {
                "best_generation_reached": 0,
                "best_step5_score": step5_avg,
                "final_template_skeleton": "Pre-established Prompt Direct Test",
                "detailed_best_report": detailed_report,
            }
            self.save_checkpoint(company_report, company_id, suffix="PRE_ESTABLISHED")
            self.prompt_continue("Step 5 (Ragas 綜合量化評估)")
            return company_report

        # ----------------------------------------------------
        # 2. 歷史資產掃描與繼承決策 (無漏洞單一來源收斂)
        # ----------------------------------------------------
        cached_assets = None
        if REUSE_EXISTING_PROFILE:
            cached_assets = self.load_cached_profile_steps(
                company_id=company_id,
                source_study=REUSE_STUDY_SOURCE,
                source_company=REUSE_COMPANY_SOURCE,
            )

        cached_source_file: str = (
            cached_assets.get("source_file", "") if cached_assets else ""
        )
        cached_entities: Dict[str, Any] = (
            cached_assets.get("entities", {}) if cached_assets else {}
        )

        cached_step1: Dict[str, Any] = (
            cached_assets.get("step1_retrieval", {}) if cached_assets else {}
        )
        cached_step2: Dict[str, Any] = (
            cached_assets.get("step2_baseline", {}) if cached_assets else {}
        )
        cached_step3: Dict[str, Any] = (
            cached_assets.get("step3_formatting", {}) if cached_assets else {}
        )
        cached_xml: str = (
            cached_assets.get("optimized_prompt_xml", "") if cached_assets else ""
        )
        cached_skeleton: str = (
            cached_assets.get("mutated_skeleton", "") if cached_assets else ""
        )
        has_step6_mutation: bool = (
            cached_assets.get("has_step6_mutation", False) if cached_assets else False
        )

        prev_gens: List[Dict[str, Any]] = (
            cached_assets.get("generations", []) if cached_assets else []
        )
        prev_sum: Dict[str, Any] = (
            cached_assets.get("final_experimental_summary", {}) if cached_assets else {}
        )
        source_comp: str = (
            cached_assets.get("source_company", "") if cached_assets else ""
        )
        source_std: str = cached_assets.get("source_study", "") if cached_assets else ""

        is_same_company = bool(cached_assets and source_comp == company_id)
        is_same_study = bool(cached_assets and source_std == CURRENT_STUDY)

        # 💡 【核心修復 1】：嚴格校驗 Step 1 與實體必須具備實質內容，非空才能繼承！
        can_inherit_step1 = bool(
            cached_assets
            and is_same_company
            and cached_step1
            and cached_entities
            and len(cached_entities) > 0
        )

        # 💡 【核心修復 3】：嚴格限制只有由 Step 6 產生的骨架才判定為 true
        has_step6_skeleton = bool(has_step6_mutation and cached_skeleton)

        # 💡 【核心修復 2】：判斷是否具備非空的實質 XML 人設
        has_valid_xml = bool(cached_xml and cached_xml.strip())

        # 決策變數初始化
        start_gen = 0
        end_gen = max_generations
        current_template = INITIAL_COMPANY_PROMPT_TEMPLATE
        best_step5_score = 0.0
        best_report = []
        final_gen = 0
        skip_step2_and_3 = False
        optimized_prompt = ""

        is_valid_resuming = bool(
            RESUME_EVOLUTION and is_same_company and is_same_study and cached_assets
        )
        if (
            RESUME_EVOLUTION
            and cached_assets
            and not (is_same_company and is_same_study)
        ):
            console.print(
                f"\n[bold yellow]⚠️ [學術防作弊門禁] 跨期刊或跨企業/年份嚴禁接續演化 Session！\n"
                f"   ↳ 系統已自動將演化重置為【從零演化模式 (世代 0 起跑)】。[/bold yellow]\n"
            )

        # ----------------------------------------------------
        # 3. 處理 Step 1：繼承事實 vs. 全新檢索評審
        # ----------------------------------------------------
        if can_inherit_step1:
            entities = cached_entities
            company_report["step1_retrieval"] = cached_step1
            console.print(
                f"\n[bold green]⚡ 成功繼承 {company_id} 之既有 Step 1 實體資料與評審數據（來源：{cached_source_file}）！[/bold green]"
            )
        else:
            console.print(
                f"\n[cyan]🔍 啟動 {company_id} 之 Step 1 全新檢索與雙軌品質評核...[/cyan]"
            )
            entities, tag_rag_map = self.run_step1_retrieval(company_id)

            console.print(
                f"\n[bold yellow]=== [Step 1 評估] 正在對 13 個實體標籤進行雙軌品質評核 (極速對齊版) ===[/bold yellow]"
            )
            step1_t0 = time.time()
            tag_eval_details = []
            total_tags = len(entities)

            async def run_step1_eval_async():
                details = []
                raw_ticker = company_id.split("_")[0].strip()
                for idx, (k, v) in enumerate(entities.items(), 1):
                    tag_t0 = time.time()
                    tag_label = ENTITY_TAGS.get(k, k)

                    tag_data = tag_rag_map[k]
                    tag_query = tag_data.get("query", f"{raw_ticker} {tag_label}")
                    tag_queries = tag_data.get("queries", [tag_query])
                    tag_contexts = tag_data.get("contexts", [])
                    tag_sources = tag_data.get("sources", "")
                    raw_items = tag_data.get("raw_items", [])
                    cr_score = tag_data.get("context_relevance_score", 0.0)

                    ctx_preview = (
                        "\n      ".join(
                            [
                                f"• {c[:90]}..." if len(c) > 90 else f"• {c}"
                                for c in tag_contexts[:3]
                            ]
                        )
                        if tag_contexts
                        else "無事實"
                    )
                    ref_preview = (
                        (tag_sources[:180] + "...")
                        if len(tag_sources) > 180
                        else (tag_sources if tag_sources else "無出處")
                    )

                    console.print(
                        f"\n   📌 [標籤 {idx:02d}/{total_tags}] 正在評估: [bold]{tag_label}[/bold]"
                    )
                    console.print(
                        f"      🔹 [真實 RAG 查詢 Query]: [cyan]{tag_query}[/cyan]"
                    )
                    console.print(
                        f"      🔹 [待評估生成文字 (Generation)]:\n      [dim]{str(v)}[/dim]"
                    )
                    console.print(
                        f"      🔹 [源頭專屬 RAG 事實 (共 {len(tag_contexts)} 條)]:\n      [dim]{ctx_preview}[/dim]"
                    )
                    console.print(
                        f"      🔹 [來源出處原文 (Reference)]:\n      [dim]{ref_preview}[/dim]"
                    )

                    # 1. RAG 原生 5 大指標 (純數值計算)
                    rag_native = compute_rag_native_metrics(
                        raw_items, context_relevance_score=cr_score
                    )
                    console.print(
                        f"      ├─ [RAG 原生 5 指標] Reranker: {rag_native['reranker_score']:.4f} | "
                        f"Fact↔Source: {rag_native['fact_source_similarity']:.4f} | "
                        f"Query↔Source: {rag_native['query_source_similarity']:.4f} | "
                        f"Query↔Fact: {rag_native['query_fact_similarity']:.4f} | "
                        f"ContextRel: {rag_native['context_relevance_score']:.4f}"
                    )

                    # 2. Ragas 生成品質 (A. 忠實度 + B. 查詢相關度 + C. 標籤本體相關度)
                    clean_ctx = [c.strip() for c in tag_contexts if c and c.strip()]
                    if not clean_ctx:
                        faith_score = 0.0
                    else:
                        faith_score = await safe_retry_ascore(
                            scorer_faithfulness,
                            {
                                "user_input": tag_queries[0],
                                "response": str(v),
                                "retrieved_contexts": clean_ctx,
                            },
                        )

                    rel_scores = []
                    for q_item in tag_queries:
                        r_val = await safe_retry_ascore(
                            scorer_relevancy, {"user_input": q_item, "response": str(v)}
                        )
                        rel_scores.append(r_val)
                    query_rel_avg = float(np.mean(rel_scores)) if rel_scores else 0.0

                    pure_tag_name = k.replace("_", " ")
                    tag_rel_score = await safe_retry_ascore(
                        scorer_relevancy,
                        {"user_input": pure_tag_name, "response": str(v)},
                    )

                    gen_avg = (faith_score + query_rel_avg + tag_rel_score) / 3.0
                    gen_res = {
                        "faithfulness": faith_score,
                        "query_relevancy": query_rel_avg,
                        "tag_relevancy": tag_rel_score,
                        "avg": gen_avg,
                    }

                    tag_combined = (rag_native["avg"] + gen_avg) / 2.0
                    tag_elapsed = time.time() - tag_t0

                    console.print(
                        f"      ├─ [Ragas 3 指標] Faithfulness: {faith_score:.4f} | "
                        f"QueryRel: {query_rel_avg:.4f} | TagRel ({pure_tag_name}): {tag_rel_score:.4f}\n"
                        f"      └─ [標籤 {idx:02d} 結算] 綜合分: [bold cyan]{tag_combined:.4f}[/bold cyan] (耗時: {tag_elapsed:.1f}s)"
                    )

                    details.append(
                        {
                            "tag_key": k,
                            "tag_label": tag_label,
                            "tag_name": pure_tag_name,
                            "rag_query_used": tag_query,
                            "rag_queries_all": tag_queries,
                            "generated_text": str(v),
                            "rag_native_metrics": rag_native,
                            "ragas_metrics": gen_res,
                            "combined_score": tag_combined,
                            "contexts_used": tag_contexts,
                        }
                    )
                return details

            try:
                loop = asyncio.get_event_loop()
                tag_eval_details = (
                    loop.run_until_complete(run_step1_eval_async())
                    if loop.is_running()
                    else asyncio.run(run_step1_eval_async())
                )
            except Exception:
                tag_eval_details = asyncio.run(run_step1_eval_async())

            avg_rag_native = (
                sum(item["rag_native_metrics"]["avg"] for item in tag_eval_details)
                / total_tags
            )
            avg_ragas = (
                sum(item["ragas_metrics"]["avg"] for item in tag_eval_details)
                / total_tags
            )
            step1_combined_avg = (avg_rag_native + avg_ragas) / 2.0
            step1_elapsed = time.time() - step1_t0

            console.print(
                f"\n  📊 [Step 1 評估完成] 總耗時: {step1_elapsed:.1f}s | "
                f"綜合均分: [bold green]{step1_combined_avg:.4f}[/bold green] "
                f"(RAG 原生均分: {avg_rag_native:.4f} | Ragas 生成均分: {avg_ragas:.4f})"
            )

            company_report["step1_retrieval"] = {
                "entities_extracted": entities,
                "rag_native_metrics": {"avg": avg_rag_native},
                "ragas_metrics": {"avg": avg_ragas},
                "combined_score": step1_combined_avg,
                "tag_evaluation_details": tag_eval_details,
            }
            self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")

            if not self.prompt_continue("Step 1 (資料檢索與篩選)"):
                company_report["pipeline_interrupted_manually"] = True
                self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")
                return company_report

        # 💡 【核心補強】：定義三位一體的 Step 2~3 完整性檢驗，任一項缺失均不准跳過
        has_valid_xml = bool(cached_xml and cached_xml.strip())
        has_valid_step2 = bool(cached_step2.get("filled_prompt_draft", "").strip())
        has_valid_step3 = bool(cached_step3)
        can_skip_step2_and_3 = bool(
            has_valid_xml and has_valid_step2 and has_valid_step3
        )

        # ----------------------------------------------------
        # 4. 判定世代起步與模板骨架
        # ----------------------------------------------------
        if is_valid_resuming:
            start_gen = len(prev_gens)
            end_gen = start_gen + max_generations
            company_report["generations"] = list(prev_gens)

            best_step5_score = prev_sum.get("best_step5_score", 0.0)
            best_report = prev_sum.get("detailed_best_report", [])
            final_gen = prev_sum.get("best_generation_reached", 0)

            if has_step6_skeleton:
                current_template = cached_skeleton
                skip_step2_and_3 = False
                console.print(
                    f"\n[bold green]🔄 啟用【情境 1：同研究接續演化 (帶優化骨架)】[/bold green]\n"
                    f"[cyan]   ↳ 繼承 Step 1 事實 + Step 6 優化骨架 | 承接最高分: {best_step5_score:.4f}\n"
                    f"   ↳ 世代順延至第 {start_gen} 代，從 Step 2 重新填充新骨架並推進...[/cyan]\n"
                )
            # 💡 【位置 1】：接續演化分支 —— 必須 XML、Step 2 草稿與 Step 3 指標三者皆在才准跳過
            elif can_skip_step2_and_3:
                company_report["step2_baseline"] = cached_step2
                company_report["step3_formatting"] = cached_step3
                optimized_prompt = cached_xml
                skip_step2_and_3 = True
                console.print(
                    f"\n[bold green]🔄 啟用【情境 1：同研究接續演化 (無優化骨架)】[/bold green]\n"
                    f"[cyan]   ↳ 完整繼承 Step 1~3 人設成果 | 世代順延至第 {start_gen} 代，直奔 Step 4 作答...[/cyan]\n"
                )
            else:
                # 缺失任一項（如只有 XML 但缺草稿）：強制從 Step 2 重新執行，修補資料鏈
                current_template = INITIAL_COMPANY_PROMPT_TEMPLATE
                skip_step2_and_3 = False
                console.print(
                    f"\n[bold yellow]⚠️ 歷史快照缺少完整的 Step 2 草稿或 Step 3 指標，系統將從 Step 2 重新填充並格式化人設。[/bold yellow]\n"
                )
        else:
            # 從零演化模式
            start_gen = 0
            end_gen = max_generations
            if has_step6_skeleton:
                current_template = cached_skeleton
                skip_step2_and_3 = False
                console.print(
                    f"\n[bold green]⚡ 成功繼承歷史優化之 Step 6 骨架，本輪演化將在 Step 2 套用新骨架！[/bold green]\n"
                )
            # 💡 【位置 2】：同企業從零演化分支 —— 同步要求三者皆在
            elif can_inherit_step1 and can_skip_step2_and_3:
                company_report["step2_baseline"] = cached_step2
                company_report["step3_formatting"] = cached_step3
                optimized_prompt = cached_xml
                skip_step2_and_3 = True
                console.print(
                    f"\n[bold green]⚡ 完整繼承同企業既有 Step 1~3 人設，第 0 代直接啟動 Step 4 作答！[/bold green]\n"
                )
            else:
                current_template = INITIAL_COMPANY_PROMPT_TEMPLATE
                skip_step2_and_3 = False

        self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")

        # ----------------------------------------------------
        # 5. 世代演化循環
        # ----------------------------------------------------
        for gen in range(start_gen, end_gen):
            gen_data = {
                "generation_index": gen,
                "template_skeleton_used": current_template,
                "step2_filled_prompt": "",
                "step3_formatting": {},
                "step4_simulation": [],
                "step5_evaluation": {},
                "step6_evolution": {},
            }
            company_report["generations"].append(gen_data)

            # 💡 只有在 skip_step2_and_3 為真且確實有 valid_xml 時才會跳過
            if skip_step2_and_3 and gen == start_gen:
                filled_prompt = cached_step2.get("filled_prompt_draft", "")
                gen_data["step2_filled_prompt"] = filled_prompt
                gen_data["step3_formatting"] = cached_step3
                # optimized_prompt 已經在上方保證非空
            else:
                # --- Step 2: 填充 COMPANY_PROMPT 骨架 ---
                filled_prompt = self.run_step2_fill(
                    company_id, entities, current_template
                )
                gen_data["step2_filled_prompt"] = filled_prompt
                company_report["step2_baseline"] = {
                    "filled_prompt_draft": filled_prompt
                }
                self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")

                if not self.prompt_continue(
                    f"Step 2 (COMPANY_PROMPT 骨架填充 - 世代 {gen})"
                ):
                    gen_data["step6_evolution"] = {"status": "interrupted_at_step2"}
                    company_report["pipeline_interrupted_manually"] = True
                    self.save_checkpoint(
                        company_report, company_id, suffix="FULL_PIPELINE"
                    )
                    return company_report

                # --- Step 3: Formatter 格式化與人設目標評核 ---
                optimized_prompt, step3_metrics = self.run_step3_format(
                    company_id, filled_prompt, gen
                )
                step3_record = {
                    "optimized_prompt_xml": optimized_prompt,
                    "structural_score": step3_metrics["structural_score"],
                    "faithfulness": step3_metrics["faithfulness"],
                    "combined_score": step3_metrics["combined_score"],
                }
                company_report["step3_formatting"] = step3_record
                gen_data["step3_formatting"] = step3_record
                self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")

                if not self.prompt_continue(
                    f"Step 3 (Formatter 格式化與優化 - 世代 {gen})"
                ):
                    gen_data["step6_evolution"] = {"status": "interrupted_at_step3"}
                    company_report["pipeline_interrupted_manually"] = True
                    self.save_checkpoint(
                        company_report, company_id, suffix="FULL_PIPELINE"
                    )
                    return company_report

            # --- Step 4: 問卷模擬答題 (各題自主 RAG 檢索與作答) ---
            sim_results = self.run_step4_simulation(
                company_id, optimized_prompt, questionnaire, gen
            )
            gen_data["step4_simulation"] = sim_results
            self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")

            if not self.prompt_continue(
                f"Step 4 (Silicon Agent 模擬問卷答題 - 世代 {gen})"
            ):
                gen_data["step6_evolution"] = {"status": "interrupted_at_step4"}
                company_report["pipeline_interrupted_manually"] = True
                self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")
                return company_report

            # --- Step 5: 雙軌量化評估 (純理由評審，分數不進 Ragas) ---
            step5_avg, detailed_report = self.run_step5_quant_evaluation(
                company_id, sim_results
            )
            console.print(f"  📊 Step 5 綜合評估分數 (世代 {gen}): {step5_avg:.4f}")

            gen_data["step5_evaluation"] = {
                "avg_score": step5_avg,
                "detailed_report": detailed_report,
            }

            # 💡 【核心鎖定】：只有當分數創新高時，才把「當前這份拿下最高分的骨架」永久存入 final_experimental_summary！
            if step5_avg > best_step5_score:
                best_step5_score = step5_avg
                best_report = detailed_report
                final_gen = gen
                best_skeleton = current_template  # 💡 鎖定最高分世代使用的骨架

                company_report["final_experimental_summary"] = {
                    "best_generation_reached": final_gen,
                    "best_step5_score": best_step5_score,
                    "final_template_skeleton": best_skeleton,  # 💡 唯一保留標準欄位，不再搞雙重命名
                    "detailed_best_report": best_report,
                }

            self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")

            if not self.prompt_continue(f"Step 5 (Ragas 綜合量化評估 - 世代 {gen})"):
                gen_data["step6_evolution"] = {"status": "interrupted_at_step5"}
                company_report["pipeline_interrupted_manually"] = True
                self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")
                return company_report

            # --- Step 6: 判斷是否達標或繼續演化 ---
            if step5_avg >= TARGET_SUCCESS_THRESHOLD:
                console.print(
                    f"  ✅ [達標] Step 5 綜合分數已達標 ({step5_avg:.2f} >= {TARGET_SUCCESS_THRESHOLD})，退出演化。"
                )
                gen_data["step6_evolution"] = {
                    "triggered": False,
                    "status": "completed",
                }
                self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")
                break
            else:
                console.print("  ❌ [未達標] 啟動 Step 6 反思與骨架演化...")
                mutated_template, reflection_text = self.run_step6_gepa_evolution(
                    company_id, current_template, detailed_report, gen
                )
                gen_data["step6_evolution"] = {
                    "triggered": True,
                    "previous_template": current_template,
                    "evolution_reflection": reflection_text,
                    "mutated_template": mutated_template,
                }
                # 💡 current_template 變更為新突變骨架以供下一代填寫，但絕不覆蓋上面的 final_experimental_summary！
                current_template = mutated_template

                self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")

                if not self.prompt_continue(
                    f"Step 6 (GEPA 骨架演化與突變 - 世代 {gen})"
                ):
                    gen_data["step6_evolution"]["status"] = "interrupted_at_step6"
                    company_report["pipeline_interrupted_manually"] = True
                    self.save_checkpoint(
                        company_report, company_id, suffix="FULL_PIPELINE"
                    )
                    return company_report

        # ----------------------------------------------------
        # 彙整最終結論存檔 (保證 final_template_skeleton 永遠是最高分的那一份)
        # ----------------------------------------------------
        best_skel_final = company_report.get("final_experimental_summary", {}).get(
            "final_template_skeleton", current_template
        )
        company_report["final_experimental_summary"] = {
            "best_generation_reached": final_gen,
            "best_step5_score": best_step5_score,
            "final_template_skeleton": best_skel_final,  # 💡 唯一標準鍵名
            "detailed_best_report": best_report,
        }
        self.save_checkpoint(company_report, company_id, suffix="FULL_PIPELINE")
        return company_report


# ==========================================
# 9. 預設建立完成的 AAPL_2015_PRE_ESTABLISHED_PROMPT
# ==========================================
AAPL_2015_PRE_ESTABLISHED_PROMPT = """有一家名為 Apple Inc. 的公司，其主要經營的業務部門包含地理區域部門（Americas, Europe, Greater China, Japan, Rest of Asia Pacific）與產品與服務類別部門（iPhone, iPad, Mac, Services, Other Products），並針對消費者 (consumers), 教育機構與用戶 (education), 企業客戶 (enterprise), 中小型企業 (small and mid-sized businesses) 與政府機構客戶提供特定的 iPhone, iPad, Mac, iPod, Apple Watch, Apple TV, Beats 產品, AirPods 等硬體設備，以及 App Store, iTunes Store, Apple Music, Apple Pay, AppleCare 服務與授權 (licensing)。

該公司目前的營運架構與市場定位呈現以下客觀事實：

在技術與日常營運層面，該公司目前運行的核心技術或平台涵蓋 iOS, macOS, watchOS, tvOS, iCloud, Siri, Touch ID, Force Touch, HealthKit, ResearchKit。其財務指標 (FinancialMetric) 顯示其研發投入為 2015年 80.67 億美元 (8,067 million) / 2016年 100.45 億美元 (100.45 億美元)；其資本支出與資金回報活動包含一項將規模擴展至 2000 億美元的資本回報計劃，其中包括季度發放超過 110 億美元的股利與各季度執行數十億美元規模的股票回購（如單季回購 50 億及 70 億美元），並包含投資 20 億美元興建歐洲數據中心；其營業費用在季度預測展望中單季介於 54 億至 59.5 億美元之間（如預期 3 月季度為 54 億至 55 億美元，9 月季度為 58.5 億至 59.5 億美元）。

在外部合作與供應鏈網絡中，該公司的供應鏈夥伴包含外包代工夥伴（主要位於亞洲，高度集中於少數代工廠與單一地點，部分產品為獨家代工）及單一來源的客製化組件供應商，雙方目前的合作範疇圍繞於硬體產品的代工製造與關鍵組件的獨家供應，並進行緊密的製造排程協同與良率產能成熟化管理。此外，企業端合作夥伴包含 IBM，雙方合作範疇圍繞於共同開發 MobileFirst for iOS 企業專用行動應用程式，將 Apple 的硬體與 IBM 的大數據分析與雲端服務進行深度整合。同時，該公司在 Markdown 文本中被記錄的戰略倡議/重大策略包含大中華區零售店擴展計畫（於2016年中前增至40家）、資本回報計畫（規模提升至2000億美元，包含提高季度股利與股票回購）、Apple Pay 國際市場拓展（進入歐洲與亞洲）、歐洲綠能數據中心建設（投資20億美元於愛爾蘭與丹麥建立100%再生能源數據中心）、企業行動化改造（與IBM合作推廣企業App）、推動醫療研究平台（ResearchKit & HealthKit）。

在經營環境面臨的挑戰上，該公司揭露的風險因素包含匯率波動（美元走強對營收與毛利率造成的負面衝擊）、供應鏈集中度與單一來源組件的短缺或延遲風險、與三星等競爭對手的長期智財權與專利訴訟、全球智慧型手機與個人電腦市場放緩及低價替代品的競爭壓力。
"""

questionnaires = {
    "SABHERWAL_2001": SABHERWAL_2001_QUESTIONS,
    "MITHAS_2011": MITHAS_2011_QUESTIONS,
    "MORGAN_2009": MORGAN_2009_QUESTIONS,
    "Question_Set": QUESTIONS_SET,
}
# ==========================================
# 10. 批次執行入口
# ==========================================
if __name__ == "__main__":
    active_questionnaire = questionnaires[CURRENT_STUDY]

    if CURRENT_STUDY == "SABHERWAL_2001":
        console.print(
            "\n[bold green]📊 已啟用第一優先問卷測試：Sabherwal & Chan (2001)[/bold green]"
        )
    elif CURRENT_STUDY == "MITHAS_2011":
        console.print(
            "\n[bold green]📊 已啟用第二優先問卷測試：Mithas et al. (2011)[/bold green]"
        )
    elif CURRENT_STUDY == "MORGAN_2009":
        console.print(
            "\n[bold green]📊 已啟用第三優先問卷測試：Morgan (2009)[/bold green]"
        )
    elif CURRENT_STUDY == "Question_Set":
        console.print("\n[bold green]📊 已啟用合併問卷測試：Question Set[/bold green]")
    else:
        console.print(
            "\n[bold red]❌ 未偵測到有效問卷測試，請檢查 CURRENT_STUDY 設定！[/bold red]"
        )
        sys.exit(1)

    pipeline = ResearchPipeline(db=db, use_mock_rag=USE_MOCK_RAG)

    console.print(
        "\n[bold magenta]====================================================[/bold magenta]"
    )
    console.print(
        "[bold magenta]🚀 正式發動全流程自演化管線 (gpt-6-luna)[/bold magenta]"
    )
    console.print(
        "[bold magenta]====================================================[/bold magenta]"
    )

    companies_list = ["META_2015_Latest"]

    for company in companies_list:
        try:
            full_report = pipeline.execute_pipeline(
                company_id=company,
                questionnaire=cast(Dict[str, Dict[str, Any]], active_questionnaire),
                max_generations=6,
                pre_established_prompt=None,
            )

            report_filename = f"./report_{CURRENT_STUDY}_{company}_FULL_PIPELINE.json"
            console.print(
                f"[bold green]🎉 公司 {company} 測試順利完成，最終報告已存至：{report_filename}[/bold green]\n"
            )

            if full_report.get("pipeline_interrupted_manually", False):
                console.print(
                    "[bold red]🛑 偵測到使用者手動中斷管線，模擬流程暫停。[/bold red]"
                )
                break

        except Exception as e:
            console.print(
                f"❌ 公司 {company} 管線執行發生未預期異常，已跳過。原因: {e}"
            )
            traceback.print_exc()
            continue
