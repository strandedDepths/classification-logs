# Entry point for the hybrid log classification pipeline.
# Orchestrates the three classification strategies (Regex, BERT, LLM)
# and decides which one to apply based on the log source.

from processor_regex import classify_with_regex
from processor_bert import classify_with_bert
from processor_llm import classify_with_llm

def classify(logs):
    """
    Classify a list of (source, log_message) tuples.

    Iterates over each log entry and delegates to classify_log(),
    which applies the appropriate classification strategy based on the source system.

    Args:
        logs (list of tuple): Each tuple is (source: str, log_msg: str).

    Returns:
        list of str: Predicted label for each log entry.
    """
    labels = []
    for source, log_msg in logs:
        label = classify_log(source, log_msg)
        labels.append(label)
    return labels

def classify_log(source, log_msg):
    """
    Apply the correct classification strategy for a single log entry.

    Strategy selection logic:
    - LegacyCRM logs are routed directly to the LLM classifier, because
      this legacy system produces complex, unstructured messages that are
      not well covered by regex rules or the training data used for BERT.
    - All other sources go through a two-step fallback chain:
        1. Regex: fast, deterministic, handles well-known patterns.
        2. BERT (Sentence Transformer + Logistic Regression): handles
           more complex patterns when regex returns no match.

    Args:
        source (str): The system that emitted the log (e.g. "LegacyCRM", "BillingSystem").
        log_msg (str): The raw log message text.

    Returns:
        str: Predicted category label (e.g. "Workflow Error", "User Action", "Unclassified").
    """

    if source == "LegacyCRM":
        label = classify_with_llm(log_msg)
    else:
        label = classify_with_regex(log_msg)
        if not label:
            label = classify_with_bert(log_msg)
    return label

def classify_csv(input_file):
    """
    Classify all log entries in a CSV file and write results to a new CSV.

    Reads a CSV that must contain 'source' and 'log_message' columns,
    runs the hybrid classification pipeline on each row, appends a
    'target_label' column, and saves the result to resources/output.csv.

    Args:
        input_file (str): Path to the input CSV file.

    Returns:
        str: Path to the output CSV file ("resources/output.csv").
    """
    import pandas as pd
    df = pd.read_csv(input_file)

    # Perform classification
    df["target_label"] = classify(list(zip(df["source"], df["log_message"])))

    # Save the modified file
    output_file = "resources/output.csv"
    df.to_csv(output_file, index=False)

    return output_file

if __name__ == '__main__':
    classify_csv("resources/test.csv")
    # logs = [
    #     ("ModernCRM", "IP 192.168.133.114 blocked due to potential attack"),
    #     ("BillingSystem", "User User12345 logged in."),
    #     ("AnalyticsEngine", "File data_6957.csv uploaded successfully by user User265."),
    #     ("AnalyticsEngine", "Backup completed successfully."),
    #     ("ModernHR", "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1 RCODE  200 len: 1583 time: 0.1878400"),
    #     ("ModernHR", "Admin access escalation detected for user 9429"),
    #     ("LegacyCRM", "Case escalation for ticket ID 7324 failed because the assigned support agent is no longer active."),
    #     ("LegacyCRM", "Invoice generation process aborted for order ID 8910 due to invalid tax calculation module."),
    #     ("LegacyCRM", "The 'BulkEmailSender' feature is no longer supported. Use 'EmailCampaignManager' for improved functionality."),
    #     ("LegacyCRM", " The 'ReportGenerator' module will be retired in version 4.0. Please migrate to the 'AdvancedAnalyticsSuite' by Dec 2025")
    # ]
    # classified_logs = classify(logs)
    # print(classified_logs)