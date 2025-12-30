import os
from dotenv import load_dotenv
from crewai.flow import Flow, start, listen, router
from pydantic import BaseModel
from openai import OpenAI

load_dotenv()

class QueryState(BaseModel):
    question: str = ""
    intent: str | None = None
    answer: str | None = None

class MathRouterFlow(Flow[QueryState]):

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = "gpt-4o-mini"

    @start()
    def classify_question(self):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classifique a pergunta do usuário como "
                        "'math' (matemática) ou 'other' (qualquer outro assunto). "
                        "Responda APENAS com uma dessas duas palavras."
                    )
                },
                {
                    "role": "user",
                    "content": self.state.question
                }
            ]
        )

        intent = response.choices[0].message.content.strip().lower()
        self.state.intent = intent

        return intent

    @router(classify_question)
    def route(self):
        if self.state.intent == "math":
            return "math"
        return "other"

    @listen("math")
    def answer_math(self):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "Você é um professor de matemática. Resolva o problema passo a passo."
                },
                {
                    "role": "user",
                    "content": self.state.question
                }
            ]
        )

        self.state.answer = response.choices[0].message.content

    @listen("other")
    def answer_other(self):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "Responda a pergunta do usuário de forma clara e objetiva."
                },
                {
                    "role": "user",
                    "content": self.state.question
                }
            ]
        )

        self.state.answer = response.choices[0].message.content

if __name__ == "__main__":
    question = input('Faça sua pergunta:')
    
    flow = MathRouterFlow()
    
    #flow.plot("math_router_flow.html")
    flow.kickoff(
    inputs={
        "question": question
    }
    )

    print("\n--- RESULTADO FINAL ---")
    print("Intent:", flow.state.intent)
    print("Resposta:", flow.state.answer)