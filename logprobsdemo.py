# Copyright (c) Microsoft. All rights reserved.

import asyncio

import numpy as np
from dotenv import load_dotenv
import os

from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion, AzureChatPromptExecutionSettings
from semantic_kernel.contents import ChatHistory

# Load environment variables from .env file
load_dotenv(override=True)

# Classification prompt (similar to the Open AI Cookbook example)
CLASSIFICATION_PROMPT = """You will be given a headline of a news article.
Classify the article into one of the following categories: Technology, Politics, Sports, and Art.
Return only the name of the category, and nothing else.
MAKE SURE your output is one of the four categories stated.
Article headline: {headline}"""

async def main():
    print("=== Semantic Kernel Azure OpenAI Logprobs Demo ===\n")
    
    # Test Cases with Semantic Kernel
    print("Testing logprobs with Semantic Kernel Azure OpenAI Integration:")
    await semantic_kernel_logprobs_demo()


async def semantic_kernel_logprobs_demo():
    """Demo using Semantic Kernel with logprobs through extra_body parameter"""
    
    # Initialize the Semantic Kernel
    kernel = Kernel()

    # Get configuration from environment variables
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    
    # Validate that all required environment variables are set
    if not all([api_key, endpoint, deployment_name, api_version]):
        raise ValueError("Missing required environment variables. Please ensure AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT_NAME, and AZURE_OPENAI_API_VERSION are set in the .env file.")

    # Add Azure Open AI chat completion service
    chat_service = AzureChatCompletion(
        api_key=api_key,
        endpoint=endpoint,
        deployment_name=deployment_name,
        api_version=api_version
    )
    kernel.add_service(chat_service)

    # Test cases
    test_cases = [
        {
            "headline": "Apple Releases New iPhone with AI Camera Features",
            "description": "Clear Technology Case"
        },
        {
            "headline": "Tennis Champion Performs in Symphony Orchestra",
            "description": "Ambiguous Sports/Art Case"
        },
        {
            "headline": "Local Mayor Signs Infrastructure Bill",
            "description": "Clear Politics Case"
        }
    ]

    for i, test_case in enumerate(test_cases, 1):
        headline = test_case["headline"]
        description = test_case["description"]
        
        print(f"\n--- Test Case {i}: {description} ---")
        print(f"Headline: {headline}")
        
        # Prepare the prompt
        prompt = CLASSIFICATION_PROMPT.format(headline=headline)

        # Configure settings with logprobs enabled via extra_body
        settings = AzureChatPromptExecutionSettings(
            max_tokens=1000,
            temperature=0,
            seed=123,
            extra_body={
                "logprobs": True,
                "top_logprobs": 4 
            }
        )

        chat_history = ChatHistory()
        chat_history.add_user_message(prompt)
        
        # Execute the chat completion
        response = await chat_service.get_chat_message_contents(
            chat_history=chat_history,
            settings=settings
        )

        category = response[0].content.strip()
        print(f"Predicted Category: {category}")

        # Extract logprobs from the inner_content
        inner_content = response[0].inner_content
        if inner_content and hasattr(inner_content, 'choices') and inner_content.choices:
            choice = inner_content.choices[0]
            if hasattr(choice, 'logprobs') and choice.logprobs and choice.logprobs.content:
                logprobs_content = choice.logprobs.content
                
                print("\n=== SEMANTIC KERNEL LOGPROBS DATA ===")
                print(f"Number of tokens: {len(logprobs_content)}")
                
                # Process each token
                for token_idx, token_info in enumerate(logprobs_content):
                    print(f"\nToken {token_idx + 1}: '{token_info.token}'")
                    print(f"  Logprob: {token_info.logprob:.6f}")
                    print(f"  Linear Probability: {np.exp(token_info.logprob) * 100:.2f}%")
                    print(f"  Bytes: {token_info.bytes}")
                    
                    if token_info.top_logprobs:
                        print(f"  Top {len(token_info.top_logprobs)} alternatives:")
                        for alt_idx, alt_logprob in enumerate(token_info.top_logprobs, 1):
                            linear_prob = np.exp(alt_logprob.logprob) * 100
                            print(f"    {alt_idx}. '{alt_logprob.token}' -> "
                                  f"logprob: {alt_logprob.logprob:.6f}, "
                                  f"probability: {linear_prob:.2f}%")
                
                # Classification analysis for first token
                if logprobs_content:
                    first_token = logprobs_content[0]
                    top_prob = np.exp(first_token.logprob) * 100
                    
                    print("\n=== CLASSIFICATION CONFIDENCE ANALYSIS ===")
                    print(f"Most confident prediction: '{first_token.token}' ({top_prob:.2f}%)")
                    
                    if first_token.top_logprobs and len(first_token.top_logprobs) > 1:
                        second_choice = first_token.top_logprobs[1]
                        second_prob = np.exp(second_choice.logprob) * 100
                        confidence_gap = top_prob - second_prob
                        print(f"Second choice: '{second_choice.token}' ({second_prob:.2f}%)")
                        print(f"Confidence gap: {confidence_gap:.2f}%")
                        
                        # Confidence level assessment
                        if top_prob > 95:
                            confidence_level = "VERY HIGH"
                        elif top_prob > 80:
                            confidence_level = "HIGH"
                        elif top_prob > 60:
                            confidence_level = "MEDIUM"
                        else:
                            confidence_level = "LOW"
                        print(f"Confidence Level: {confidence_level}")
                    
                    # Calculate entropy (uncertainty)
                    entropy = -sum([np.exp(lp.logprob) * lp.logprob for lp in first_token.top_logprobs])
                    print(f"Model Uncertainty (entropy): {entropy:.4f}")
            else:
                print("No logprobs data found in response")
        else:
            print("Unable to access logprobs from inner content")
            
        print("=" * 60)


# Run the async main function
if __name__ == "__main__":
    print("=== Simplified Logprobs Analysis ===")
    print("This script demonstrates:")
    print("1. Basic classification with Semantic Kernel")
    print("2. Detailed logprobs analysis with 3 test cases")
    print("3. Exact logprobs response data structure")
    print("=" * 60)
    
    asyncio.run(main())
    
    print("\n" + "=" * 60)
    print("✓ Logprobs data successfully retrieved and analyzed")
    print("✓ Raw response structure displayed")
    print("✓ Token-by-token breakdown shown")
    print("✓ Confidence metrics calculated")