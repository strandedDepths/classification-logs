# processor_llm.py
# Third (and most powerful) stage of the hybrid classification pipeline.
# Used exclusively for logs from LegacyCRM, which are complex and unstructured,
# and for which there is insufficient labeled training data to train a BERT model.
#
# Delegates classification to a Groq-hosted LLM (LLaMA 3.3 70B) via a zero-shot
# prompt. The model is asked to pick a category and wrap it in XML-like tags so
# the answer can be extracted reliably with a simple regex.


from dotenv import load_dotenv
from groq import Groq
import json
import re


load_dotenv()

groq = Groq()

def classify_with_llm(log_msg):
    """
    Classify a log message using a zero-shot LLM prompt via the Groq API.

    The model is given a closed set of categories to choose from:
        - "Workflow Error"       : process or business logic failures
        - "Deprecation Warning"  : notices about features being retired
        - "Unclassified"         : when the message doesn't fit either category

    The LLM is instructed to wrap its answer in <category> tags, which are then
    extracted with a regex so we get a clean label string regardless of any
    surrounding explanation text.

    Args:
        log_msg (str): The raw log text to classify.

    Returns:
        str: One of "Workflow Error", "Deprecation Warning", or "Unclassified".
    """
    # Zero-shot prompt — no examples needed; category names are self-explanatory
    # enough for a 70B model to handle reliably.
    """
    Generate a variant of the input sentence. For example,
    If input sentence is "User session timed out unexpectedly, user ID: 9250.",
    variant would be "Session timed out for user 9251"
    """
    prompt = f'''Classify the log message into one of these categories: 
    (1) Workflow Error, (2) Deprecation Warning.
    If you can't figure out a category, use "Unclassified".
    Put the category inside <category> </category> tags. 
    Log message: {log_msg}'''

    chat_completion = groq.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        # model="llama-3.3-70b-versatile",
        model="llama-3.3-70b-versatile",
        temperature=0.5
    )

    content = chat_completion.choices[0].message.content
    match = re.search(r'<category>(.*)<\/category>', content, flags=re.DOTALL)
    category = "Unclassified"
    if match:
        category = match.group(1)

    return category


if __name__ == "__main__":
    print(classify_with_llm(
        "Case escalation for ticket ID 7324 failed because the assigned support agent is no longer active."))
    print(classify_with_llm(
        "The 'ReportGenerator' module will be retired in version 4.0. Please migrate to the 'AdvancedAnalyticsSuite' by Dec 2025"))
    print(classify_with_llm("System reboot initiated by user 12345."))