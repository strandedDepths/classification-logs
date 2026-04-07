# processor_regex.py
# First stage of the hybrid classification pipeline.
# Uses hand-crafted regular expressions to classify log messages that follow
# well-known, predictable patterns — fast and deterministic, no model required.
# Returns None when no pattern matches, signalling the pipeline to try the next stage.

import re
def classify_with_regex(log_message):
    """
    Attempt to classify a log message using predefined regex patterns.

    Each pattern is mapped to a human-readable category label. Patterns are
    evaluated in definition order; the first match wins and is returned immediately.

    Categories currently covered:
        - "User Action"         : login/logout events, account creation
        - "System Notification" : backups, reboots, file uploads, system updates, disk cleanup

    Args:
        log_message (str): The raw log text to classify.

    Returns:
        str | None: The matched category label, or None if no pattern matched.
                    Returning None lets classify.py fall through to the BERT classifier.
    """
    # Map of regex pattern -> category label.
    # Patterns use wildcards (.*) and alternations (|) to stay concise while
    # covering natural variation in log wording (e.g. "Backup started" vs "Backup ended").
    
    regex_patterns = {
        r"User User\d+ logged (in|out).": "User Action",
        r"Backup (started|ended) at .*": "System Notification",
        r"Backup completed successfully.": "System Notification",
        r"System updated to version .*": "System Notification",
        r"File .* uploaded successfully by user .*": "System Notification",
        r"Disk cleanup completed successfully.": "System Notification",
        r"System reboot initiated by user .*": "System Notification",
        r"Account with ID .* created by .*": "User Action"
    }
    for pattern, label in regex_patterns.items():
        if re.search(pattern, log_message,re.IGNORECASE):
            return label
    return None

if __name__ == "__main__":
    print(classify_with_regex("Backup completed successfully."))
    print(classify_with_regex("Account with ID 1234 created by User1."))
    print(classify_with_regex("Hey Bro, chill ya!"))