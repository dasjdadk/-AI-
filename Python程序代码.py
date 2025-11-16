import time
import random
import json
from datetime import datetime, timedelta
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy

import numpy as np

# 检查NumPy版本并给出提示
if np.__version__ >= '2.0.0':
    import warnings
    warnings.warn("检测到NumPy 2.x版本，可能存在兼容性问题。建议降级到numpy<2版本。", UserWarning)

# 后续正常使用代码...

# 加载NLP模型
try:
    nlp = spacy.load("zh_core_web_sm")
except:
    print("正在下载语言模型，请稍候...")
    import os
    os.system("python -m spacy download zh_core_web_sm")
    nlp = spacy.load("zh_core_web_sm")

class UserProfile:
    """用户画像类，用于存储和管理用户信息与偏好"""
    
    def __init__(self, user_id):
        self.user_id = user_id
        self.basic_info = {
            "age": None,
            "income_level": None,
            "risk_tolerance": "中等",  # 低/中/高
            "financial_goals": [],
            "product_usage": {}
        }
        self.interaction_history = []
        self.preferences = {
            "notification_frequency": "daily",
            "preferred_contact_time": "evening",
            "language_style": "formal"  # formal/casual
        }
    
    def update_info(self, key, value):
        """更新用户基本信息"""
        if key in self.basic_info:
            self.basic_info[key] = value
            return True
        return False
    
    def add_interaction(self, query, response, timestamp=None):
        """添加交互历史"""
        if not timestamp:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.interaction_history.append({
            "timestamp": timestamp,
            "query": query,
            "response": response
        })
    
    def get_recent_interactions(self, n=5):
        """获取最近的交互记录"""
        return self.interaction_history[-n:]
    
    def to_dict(self):
        """转换为字典格式，便于存储和传输"""
        return {
            "user_id": self.user_id,
            "basic_info": self.basic_info,
            "interaction_history": self.interaction_history,
            "preferences": self.preferences
        }


class FinancialKnowledgeBase:
    """金融知识库，存储常见问题和解答"""
    
    def __init__(self):
        self.knowledge = {
            "账户相关": [
                {"question": "如何开通账户", "answer": "您可以在APP首页点击'开户'按钮，按照指引完成身份验证和信息填写即可开通账户。整个过程大约需要5分钟。", "keywords": ["开户", "开通账户", "注册"]},
                {"question": "如何查询余额", "answer": "您可以在APP首页查看账户余额，或点击'我的账户'进行详细查询。我们也支持设置余额变动提醒。", "keywords": ["余额", "查询余额", "账户余额"]},
                {"question": "忘记密码怎么办", "answer": "您可以在登录页面点击'忘记密码'，通过手机验证码或人脸识别重置密码。为了安全，重置后请立即更新您的安全问题。", "keywords": ["忘记密码", "密码重置", "找回密码"]}
            ],
            "转账支付": [
                {"question": "转账限额是多少", "answer": "普通用户单笔转账限额为5万元，单日累计限额为20万元。VIP用户可享受更高限额，具体可在'我的权益'中查看。", "keywords": ["转账限额", "限额多少", "转账限制"]},
                {"question": "转账到账时间", "answer": "同行转账通常实时到账，跨行转账在工作日9:00-17:00间一般2小时内到账，非工作时间可能延迟至下一工作日处理。", "keywords": ["到账时间", "转账多久到账", "到账时效"]},
                {"question": "如何设置转账提醒", "answer": "您可以在'设置-通知中心'开启转账提醒功能，支持短信和APP推送两种方式。您还可以自定义提醒阈值。", "keywords": ["转账提醒", "设置提醒", "通知设置"]}
            ],
            "理财产品": [
                {"question": "推荐适合新手的理财产品", "answer": "对于新手用户，我们推荐'安稳宝'和'成长计划'两款产品，风险较低且收益稳定，起投金额仅为100元。", "keywords": ["新手理财", "推荐理财", "入门理财"]},
                {"question": "理财产品的风险等级", "answer": "我们的理财产品分为五个风险等级：R1（极低风险）、R2（低风险）、R3（中风险）、R4（中高风险）、R5（高风险）。您可以根据自己的风险承受能力选择。", "keywords": ["风险等级", "理财风险", "风险分类"]},
                {"question": "如何赎回理财产品", "answer": "您可以在'我的理财'中找到对应产品，点击'赎回'按钮操作。不同产品的赎回规则不同，部分产品可能有赎回费用或锁定期，请提前查看产品说明。", "keywords": ["赎回理财", "取出理财", "理财提现"]}
            ],
            "贷款相关": [
                {"question": "如何申请贷款", "answer": "您可以在APP首页点击'贷款'，选择适合的贷款产品后按照指引填写信息即可申请。系统将在1-3个工作日内完成审核。", "keywords": ["申请贷款", "贷款流程", "如何贷款"]},
                {"question": "贷款利率是多少", "answer": "我们的贷款利率根据产品类型和您的信用评分而定，一般在4.35%-10.8%之间。您可以在申请页面查看具体利率。", "keywords": ["贷款利率", "利息多少", "贷款费用"]},
                {"question": "如何查询还款计划", "answer": "您可以在'我的贷款'中查看详细的还款计划，包括每期还款金额、还款日期等信息。我们也会在还款日前3天向您发送提醒。", "keywords": ["还款计划", "还款查询", "还款日期"]}
            ]
        }
        
        # 预处理知识库用于相似度计算
        self.questions = []
        self.answers = []
        self.categories = []
        for category, items in self.knowledge.items():
            for item in items:
                self.questions.append(item["question"])
                self.answers.append(item["answer"])
                self.categories.append(category)
        
        # 创建TF-IDF向量器
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.questions)
    
    def find_most_similar(self, query, threshold=0.3):
        """通过余弦相似度找到最匹配的问题"""
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        max_idx = np.argmax(similarities)
        
        if similarities[max_idx] >= threshold:
            return {
                "question": self.questions[max_idx],
                "answer": self.answers[max_idx],
                "category": self.categories[max_idx],
                "similarity": float(similarities[max_idx])
            }
        return None
    
    def get_category_questions(self, category):
        """获取特定类别的问题列表"""
        return self.knowledge.get(category, [])


class AIFinancialAdvisor:
    """AI金融顾问类，处理用户查询并提供个性化服务"""
    
    def __init__(self):
        self.kb = FinancialKnowledgeBase()
        self.users = {}  # 存储用户信息，key为user_id
        self.products = self._load_products()
    
    def _load_products(self):
        """加载金融产品信息"""
        return {
            " savings": [
                {"name": "活期宝", "risk": "极低", "return": "2.3%", "liquidity": "高", "min_amount": 1},
                {"name": "定期盈", "risk": "低", "return": "3.5%", "liquidity": "中", "min_amount": 1000}
            ],
            "investment": [
                {"name": "稳健增长组合", "risk": "中", "return": "5.2%", "liquidity": "中", "min_amount": 5000},
                {"name": "进取型基金组合", "risk": "高", "return": "8.7%", "liquidity": "中低", "min_amount": 10000}
            ],
            "loan": [
                {"name": "闪电贷", "rate": "6.5%", "max_amount": 300000, "term": "1-36个月"},
                {"name": "消费分期", "rate": "4.8%", "max_amount": 50000, "term": "3-24个月"}
            ]
        }
    
    def get_user(self, user_id):
        """获取用户信息，如果不存在则创建新用户"""
        if user_id not in self.users:
            self.users[user_id] = UserProfile(user_id)
        return self.users[user_id]
    
    def analyze_query(self, query):
        """分析用户查询，提取关键信息"""
        doc = nlp(query)
        entities = [ent.text for ent in doc.ents]
        keywords = [token.text for token in doc if not token.is_stop and token.is_alpha]
        
        # 识别查询意图
        intent = "general"
        if any(key in ["开户", "账户", "注册"] for key in keywords):
            intent = "account_management"
        elif any(key in ["转账", "支付", "汇款"] for key in keywords):
            intent = "transfer_payment"
        elif any(key in ["理财", "投资", "基金", "收益"] for key in keywords):
            intent = "investment"
        elif any(key in ["贷款", "借款", "还款", "利率"] for key in keywords):
            intent = "loan"
        
        return {
            "entities": entities,
            "keywords": keywords,
            "intent": intent
        }
    
    def generate_personalized_response(self, user, query_analysis, similar_answer=None):
        """生成个性化回复"""
        user_info = user.basic_info
        response = ""
        
        # 根据用户风险承受能力调整投资相关回复
        if query_analysis["intent"] == "investment" and user_info["risk_tolerance"]:
            if similar_answer:
                response = similar_answer["answer"]
                # 添加个性化建议
                if user_info["risk_tolerance"] == "低":
                    response += "\n根据您的风险偏好，我们特别推荐低风险的'活期宝'产品，适合稳健型投资者。"
                elif user_info["risk_tolerance"] == "高":
                    response += "\n根据您的风险偏好，您可能会对'进取型基金组合'感兴趣，该产品有较高的收益潜力。"
        elif similar_answer:
            response = similar_answer["answer"]
        
        # 根据用户语言风格调整语气
        if user.preferences["language_style"] == "casual" and response:
            response = self._convert_to_casual(response)
        
        return response
    
    def _convert_to_casual(self, text):
        """将正式语气转换为口语化表达"""
        conversions = {
            "您": "你",
            "可以": "可以呀",
            "即可": "就好啦",
            "请": "麻烦",
            "大约": "大概",
            "按照指引": "跟着提示",
            "完成": "弄好"
        }
        for formal, casual in conversions.items():
            text = text.replace(formal, casual)
        return text
    
    def recommend_products(self, user):
        """基于用户画像推荐金融产品"""
        user_info = user.basic_info
        recommendations = []
        explanations = []
        
        # 考虑风险承受能力
        if user_info["risk_tolerance"] == "低":
            # 推荐低风险产品
            recommendations.extend(self.products["savings"])
            explanations.append(f"根据您的低风险偏好，我们推荐了安全性高、波动小的储蓄类产品。")
        elif user_info["risk_tolerance"] == "高":
            # 推荐高风险高收益产品
            recommendations.extend(self.products["investment"][1:])
            explanations.append(f"考虑到您能承受较高风险，我们推荐了潜在收益更高的投资组合。")
        else:  # 中等风险
            recommendations.append(self.products["savings"][1])  # 定期盈
            recommendations.append(self.products["investment"][0])  # 稳健增长组合
            explanations.append(f"根据您的中等风险偏好，我们推荐了平衡型的投资组合。")
        
        # 考虑收入水平
        if user_info["income_level"]:
            if user_info["income_level"] == "低收入":
                # 过滤高门槛产品
                recommendations = [p for p in recommendations if p.get("min_amount", 0) <= 1000]
                explanations.append(f"考虑到您的收入水平，我们筛选了低门槛的产品。")
            elif user_info["income_level"] == "高收入":
                explanations.append(f"以您的收入水平，可以考虑增加投资比例以获得更高回报。")
        
        return {
            "recommendations": recommendations,
            "explanations": explanations
        }
    
    def process_query(self, user_id, query):
        """处理用户查询的主函数"""
        user = self.get_user(user_id)
        
        # 分析查询
        query_analysis = self.analyze_query(query)
        
        # 查找最相似的问题
        similar_answer = self.kb.find_most_similar(query)
        
        # 生成回复
        if similar_answer:
            response = self.generate_personalized_response(user, query_analysis, similar_answer)
            # 对于投资相关查询，主动提供产品推荐
            if query_analysis["intent"] == "investment" and random.random() < 0.5:
                recs = self.recommend_products(user)
                response += "\n\n为您推荐以下适合的产品："
                for i, prod in enumerate(recs["recommendations"][:2]):
                    response += f"\n{i+1}. {prod['name']}：风险{prod['risk']}，预期收益{prod['return']}"
                response += "\n推荐理由：" + "；".join(recs["explanations"])
        else:
            # 无法识别的问题，转接人工
            response = "很抱歉，我暂时无法理解您的问题。已为您转接人工客服，客服将在1-2分钟内回复您。"
        
        # 记录交互历史
        user.add_interaction(query, response)
        
        return {
            "response": response,
            "query_analysis": query_analysis,
            "user_profile": user.to_dict()
        }
    
    def update_user_profile(self, user_id, info_dict):
        """更新用户画像信息"""
        user = self.get_user(user_id)
        success = True
        for key, value in info_dict.items():
            if not user.update_info(key, value):
                success = False
        return success
    
    def get_bill_analysis(self, user_id, months=3):
        """生成账单分析报告"""
        user = self.get_user(user_id)
        
        # 模拟账单数据
        categories = ["餐饮", "购物", "交通", "娱乐", "住房", "其他"]
        bill_data = []
        for i in range(months):
            month = (datetime.now() - timedelta(days=i*30)).strftime("%Y-%m")
            expenses = {cat: round(random.uniform(500, 3000), 2) for cat in categories}
            total = round(sum(expenses.values()), 2)
            bill_data.append({
                "month": month,
                "expenses": expenses,
                "total": total
            })
        
        # 分析消费习惯
        avg_monthly = round(sum(b["total"] for b in bill_data) / months, 2)
        top_category = max(categories, key=lambda c: sum(b["expenses"][c] for b in bill_data))
        
        # 生成建议
        suggestions = []
        if top_category == "餐饮" and sum(b["expenses"]["餐饮"] for b in bill_data) / sum(b["total"] for b in bill_data) > 0.3:
            suggestions.append("您在餐饮方面的支出占比较高，建议可以尝试每周自己做饭2-3次，既能节省开支又更健康。")
        
        if bill_data[0]["total"] > bill_data[-1]["total"] * 1.2:  # 最近一个月比三个月前增加20%以上
            suggestions.append("您的支出近几个月有明显上升趋势，建议设置月度预算并定期查看支出提醒。")
        
        return {
            "bill_data": bill_data,
            "analysis": {
                "average_monthly_spending": avg_monthly,
                "top_spending_category": top_category,
                "monthly_trend": "上升" if bill_data[0]["total"] > bill_data[-1]["total"] else "下降" if bill_data[0]["total"] < bill_data[-1]["total"] else "平稳"
            },
            "suggestions": suggestions
        }


class BankingAppInterface:
    """银行APP接口，模拟与前端的交互"""
    
    def __init__(self):
        self.ai_advisor = AIFinancialAdvisor()
        self.current_user_id = None
    
    def login(self, user_id):
        """用户登录"""
        self.current_user_id = user_id
        user = self.ai_advisor.get_user(user_id)
        return f"用户 {user_id} 登录成功！欢迎使用智能金融助手。"
    
    def chat(self, query):
        """与AI助手聊天"""
        if not self.current_user_id:
            return "请先登录"
        
        result = self.ai_advisor.process_query(self.current_user_id, query)
        return result["response"]
    
    def update_profile(self, info_dict):
        """更新用户资料"""
        if not self.current_user_id:
            return "请先登录"
        
        success = self.ai_advisor.update_user_profile(self.current_user_id, info_dict)
        return "资料更新成功" if success else "部分资料更新失败"
    
    def get_bill_report(self, months=3):
        """获取账单分析报告"""
        if not self.current_user_id:
            return "请先登录"
        
        report = self.ai_advisor.get_bill_analysis(self.current_user_id, months)
        
        # 格式化报告
        report_str = "===== 账单分析报告 =====\n"
        report_str += f"近{months}个月平均月支出：¥{report['analysis']['average_monthly_spending']}\n"
        report_str += f"主要消费类别：{report['analysis']['top_spending_category']}\n"
        report_str += f"支出趋势：{report['analysis']['monthly_trend']}\n\n"
        report_str += "消费建议：\n"
        for i, suggestion in enumerate(report["suggestions"], 1):
            report_str += f"{i}. {suggestion}\n"
        
        return report_str
    
    def get_product_recommendations(self):
        """获取产品推荐"""
        if not self.current_user_id:
            return "请先登录"
        
        user = self.ai_advisor.get_user(self.current_user_id)
        recs = self.ai_advisor.recommend_products(user)
        
        rec_str = "===== 为您推荐的金融产品 =====\n"
        for i, prod in enumerate(recs["recommendations"], 1):
            if "risk" in prod:  # 投资类产品
                rec_str += f"{i}. {prod['name']}：风险{prod['risk']}，预期收益{prod['return']}，起投金额¥{prod['min_amount']}\n"
            else:  # 贷款类产品
                rec_str += f"{i}. {prod['name']}：利率{prod['rate']}，最高额度¥{prod['max_amount']}\n"
        
        rec_str += "\n推荐理由：\n"
        for i, reason in enumerate(recs["explanations"], 1):
            rec_str += f"{i}. {reason}\n"
        
        return rec_str


# 演示程序
def demo():
    print("===== 智能金融助手演示 =====")
    app = BankingAppInterface()
    
    # 用户登录
    user_id = input("请输入您的用户ID：")
    print(app.login(user_id))
    print()
    
    # 更新用户资料
    print("为了提供更个性化的服务，请完善以下信息（可选）")
    age = input("您的年龄：")
    income = input("您的收入水平（低收入/中等收入/高收入）：")
    risk = input("您的风险承受能力（低/中/高）：")
    
    info = {}
    if age:
        info["age"] = int(age)
    if income:
        info["income_level"] = income
    if risk:
        info["risk_tolerance"] = risk
    
    if info:
        print(app.update_profile(info))
    print()
    
    # 交互示例
    print("智能金融助手已就绪，您可以开始提问了（输入'退出'结束）")
    while True:
        query = input("您：")
        if query == "退出":
            break
        if query == "账单分析":
            print(app.get_bill_report())
        elif query == "产品推荐":
            print(app.get_product_recommendations())
        else:
            print("助手：", app.chat(query))
        print()
    
    print("感谢使用智能金融助手，再见！")


if __name__ == "__main__":
    demo()