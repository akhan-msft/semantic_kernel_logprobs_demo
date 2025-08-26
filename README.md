# Semantic Kernel Logprobs Demo

A sample implementation of logprobs analysis using [Semantic Kernel](https://github.com/microsoft/semantic-kernel) and Azure OpenAI Chat Completion API.

## Overview

This project demonstrates how to use logprobs (log probabilities) for **classification confidence analysis** based on the [OpenAI Cookbook logprobs example](https://cookbook.openai.com/examples/using_logprobs). The implementation uses Semantic Kernel with Azure OpenAI instead of the direct OpenAI API.

## Features

- **News Article Classification**: Classify headlines into Technology, Politics, Sports, and Art categories
- **Confidence Analysis**: Assess model certainty using logprobs and linear probabilities
- **Token-level Breakdown**: Detailed analysis of each token's probability distribution
- **Uncertainty Metrics**: Calculate entropy and confidence gaps between predictions

## Setup

1. Install dependencies:
   ```bash
   pip install semantic-kernel python-dotenv numpy
   ```

2. Configure environment variables in `.env`:
   ```
   AZURE_OPENAI_API_KEY=your_api_key_here
   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
   AZURE_OPENAI_DEPLOYMENT_NAME=your_deployment_name
   AZURE_OPENAI_API_VERSION=2024-12-01-preview
   ```

3. Run the demo:
   ```bash
   python logprobsdemo.py
   ```

## Example Output

```
--- Test Case 1: Clear Technology Case ---
Headline: Apple Releases New iPhone with AI Camera Features
Predicted Category: Technology

=== CLASSIFICATION CONFIDENCE ANALYSIS ===
Most confident prediction: 'Technology' (100.00%)
Confidence Level: VERY HIGH
Model Uncertainty (entropy): 0.0000
```

## Key Differences from OpenAI Cookbook

- Uses **Semantic Kernel** instead of direct OpenAI client
- Implements **Azure OpenAI Chat Completion** service
- Logprobs enabled via `extra_body` parameter in execution settings
- Environment-based configuration for secure credential management

## Reference

Based on the OpenAI Cookbook example: [Using logprobs](https://cookbook.openai.com/examples/using_logprobs)
