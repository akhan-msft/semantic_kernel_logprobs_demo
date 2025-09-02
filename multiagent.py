import asyncio
import os
import numpy as np
from dotenv import load_dotenv
from semantic_kernel.agents import ChatCompletionAgent, ChatHistoryAgentThread
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion, AzureChatPromptExecutionSettings
from semantic_kernel.functions import KernelArguments

# Load environment variables from .env file
load_dotenv(override=True)

# Get configuration from environment variables
api_key = os.getenv("AZURE_OPENAI_API_KEY")
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
api_version = os.getenv("AZURE_OPENAI_API_VERSION")

# Validate that all required environment variables are set
if not all([api_key, endpoint, deployment_name, api_version]):
    raise ValueError("Missing required environment variables. Please ensure AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT_NAME, and AZURE_OPENAI_API_VERSION are set in the .env file.")

billing_agent = ChatCompletionAgent(
    service=AzureChatCompletion(
        api_key=api_key,
        endpoint=endpoint,
        deployment_name=deployment_name,
        api_version=api_version
    ), 
    name="BillingAgent", 
    instructions="You handle billing issues like charges, payment methods, cycles, fees, discrepancies, and payment failures."
)

refund_agent = ChatCompletionAgent(
    service=AzureChatCompletion(
        api_key=api_key,
        endpoint=endpoint,
        deployment_name=deployment_name,
        api_version=api_version
    ),
    name="RefundAgent",
    instructions="Assist users with refund inquiries, including eligibility, policies, processing, and status updates.",
)

triage_agent = ChatCompletionAgent(
    service=AzureChatCompletion(
        api_key=api_key,
        endpoint=endpoint,
        deployment_name=deployment_name,
        api_version=api_version
    ),
    name="TriageAgent",
    instructions="Evaluate user requests and forward them to BillingAgent or RefundAgent for targeted assistance."
    " Provide the full answer to the user containing any information from the agents",
    plugins=[billing_agent, refund_agent],
    arguments=KernelArguments(
        settings=AzureChatPromptExecutionSettings(
            max_tokens=4000, 
            temperature=0.0, 
            extra_body={"logprobs": True, "top_logprobs": 5}
        )
    ),
)

thread: ChatHistoryAgentThread = None

def analyze_confidence(confidence):
    """Simple confidence level interpretation"""
    if confidence > 95:
        return "VERY HIGH"
    elif confidence > 80:
        return "HIGH"
    elif confidence > 60:
        return "MEDIUM"
    else:
        return "LOW"

def classify_request_intent(user_input):
    """Classify user request into billing, refund, or other category"""
    user_input_lower = user_input.lower()
    
    billing_keywords = ['billing', 'bill', 'charge', 'payment', 'invoice', 'subscription', 'account', 'statement']
    refund_keywords = ['refund', 'return', 'money back', 'reimbursement', 'cancel', 'reverse']
    
    billing_score = sum(1 for keyword in billing_keywords if keyword in user_input_lower)
    refund_score = sum(1 for keyword in refund_keywords if keyword in user_input_lower)
    
    if billing_score > refund_score:
        return "BILLING"
    elif refund_score > billing_score:
        return "REFUND"
    else:
        return "OTHER"

def analyze_triage_confidence(logprobs_content, predicted_category):
    """Analyze confidence based on category-specific tokens"""
    if not logprobs_content:
        return None
    
    # Look for category-related tokens in the response
    billing_tokens = ['billing', 'bill', 'charge', 'payment', 'invoice', 'account']
    refund_tokens = ['refund', 'return', 'money', 'back', 'reimbursement']
    
    category_confidences = []
    
    for token_info in logprobs_content[:20]:  # Check first 20 tokens
        token_lower = token_info.token.lower().strip()
        confidence = np.exp(token_info.logprob) * 100
        
        if any(keyword in token_lower for keyword in billing_tokens):
            category_confidences.append(('BILLING', token_info.token, confidence))
        elif any(keyword in token_lower for keyword in refund_tokens):
            category_confidences.append(('REFUND', token_info.token, confidence))
    
    return category_confidences

async def main() -> None:
    print("Welcome to the chat bot!\n  Type 'exit' to exit.\n  Try to get some billing or refund help.")
    while True:
        user_input = input("User:> ")

        if user_input.lower().strip() == "exit":
            print("\n\nExiting chat...")
            return False

        response = await triage_agent.get_response(
            messages=user_input,
            thread=thread,
        )

        if response:
            print(f"Agent :> {response}")
            
            # Classification confidence analysis
            print("\n=== TRIAGE CLASSIFICATION CONFIDENCE ===")
            
            # First, classify the user input
            predicted_category = classify_request_intent(user_input)
            print(f"User Request Classification: {predicted_category}")
            
            if hasattr(response, 'inner_content') and response.inner_content:
                inner_content = response.inner_content
                if hasattr(inner_content, 'choices') and inner_content.choices:
                    choice = inner_content.choices[0]
                    if hasattr(choice, 'logprobs') and choice.logprobs and choice.logprobs.content:
                        logprobs_content = choice.logprobs.content
                        print(f"✓ Logprobs enabled - analyzing {len(logprobs_content)} tokens")
                        
                        # Analyze category-specific confidence
                        category_confidences = analyze_triage_confidence(logprobs_content, predicted_category)
                        
                        if category_confidences:
                            print("\nCategory-specific token confidence:")
                            billing_confidences = [conf for cat, token, conf in category_confidences if cat == 'BILLING']
                            refund_confidences = [conf for cat, token, conf in category_confidences if cat == 'REFUND']
                            
                            if billing_confidences:
                                avg_billing = sum(billing_confidences) / len(billing_confidences)
                                print(f"  BILLING tokens: {len(billing_confidences)} found, avg confidence: {avg_billing:.2f}% ({analyze_confidence(avg_billing)})")
                                
                            if refund_confidences:
                                avg_refund = sum(refund_confidences) / len(refund_confidences)
                                print(f"  REFUND tokens: {len(refund_confidences)} found, avg confidence: {avg_refund:.2f}% ({analyze_confidence(avg_refund)})")
                            
                            # Show specific high-confidence category tokens
                            print("\nHigh-confidence category tokens:")
                            for category, token, confidence in category_confidences:
                                if confidence > 80:
                                    print(f"  '{token}' -> {category} ({confidence:.2f}%)")
                        
                        # Overall response confidence (first few tokens)
                        first_tokens_conf = [np.exp(token.logprob) * 100 for token in logprobs_content[:5]]
                        if first_tokens_conf:
                            avg_start_confidence = sum(first_tokens_conf) / len(first_tokens_conf)
                            print(f"\nOverall response confidence: {avg_start_confidence:.2f}% ({analyze_confidence(avg_start_confidence)})")
                        
                        # Classification match assessment
                        response_text = str(response).lower()
                        if predicted_category == "BILLING" and any(word in response_text for word in ['billing', 'bill', 'charge', 'payment']):
                            print("✅ Classification MATCH: Response aligns with billing request")
                        elif predicted_category == "REFUND" and any(word in response_text for word in ['refund', 'return', 'money back']):
                            print("✅ Classification MATCH: Response aligns with refund request")
                        elif predicted_category == "OTHER":
                            print("ℹ️  General request: Response provides general information")
                        else:
                            print("⚠️  Classification MISMATCH: Review triage logic")
                            
                    else:
                        print("✗ No logprobs data found")
                else:
                    print("✗ No choices found in response")
            else:
                print("✗ No inner_content found")
            print("=" * 60)

# Agent :> I understand that you were charged twice for your subscription last month, and I'm here to assist you with resolving this issue. Here’s what we need to do next:

# 1. **Billing Inquiry**:
#    - Please provide the email address or account number associated with your subscription, the date(s) of the charges, and the amount charged. This will allow the billing team to investigate the discrepancy in the charges.

# 2. **Refund Process**:
#    - For the refund, please confirm your subscription type and the email address associated with your account.
#    - Provide the dates and transaction IDs for the charges you believe were duplicated.

# Once we have these details, we will be able to:

# - Check your billing history for any discrepancies.
# - Confirm any duplicate charges.
# - Initiate a refund for the duplicate payment if it qualifies. The refund process usually takes 5-10 business days after approval.

# Please provide the necessary details so we can proceed with resolving this issue for you.


if __name__ == "__main__":
    asyncio.run(main())