
import pandas as pd
import mock_llm

from pathlib import Path
from llm_client import call_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def classify_function(prompt_value):
    """Convert prompt messages and send them to the mock chat API."""
    messages = []

    for message in prompt_value.to_messages():
        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }[message.type]

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages, temperature=0.0, max_tokens=100)


def run_classifier(tickets, system_prompt):
    """Classify every readable ticket and count recovered rate limits."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{ticket_text}")
    ])

    chain = prompt | classify_function | StrOutputParser()

    original_post = mock_llm.post
    statuses = []

    def tracked_post(*args, **kwargs):
        """Track HTTP statuses returned by the mock API."""
        response = original_post(*args, **kwargs)
        statuses.append(response.status_code)
        return response

    mock_llm.reset()
    mock_llm.post = tracked_post

    try:
        predictions = []

        for _, row in tickets.iterrows():
            prediction = chain.invoke({
                "system_prompt": system_prompt,
                "ticket_text": row["text"]
            })
            predictions.append(prediction.strip())

    finally:
        mock_llm.post = original_post

    recovered_429 = statuses.count(429)

    return predictions, recovered_429


def report_results(name, predictions, tickets, recovered):
    """Print valid-label count, accuracy and recovered rate limits."""
    allowed = {
        "billing", "signal", "plan_change", "cancellation"
    }

    valid_count = sum(p in allowed for p in predictions)

    correct_count = sum(
        p == actual
        for p, actual in zip(predictions, tickets["true_category"])
    )

    print(f"\n{name}")
    print("Valid labels:", valid_count, "/", len(tickets))
    print("Correct:", correct_count, "/", len(tickets))
    print("Accuracy:", round(correct_count / len(tickets) * 100, 2), "%")
    print("Recovered rate limits:", recovered)


def main():
    """Run weak, zero-shot and few-shot ticket classification."""
    tickets = pd.read_csv("data/raw/tickets.csv")
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    # Remove the four unreadable tickets.
    tickets = tickets[tickets["text"].str.strip() != "..."].copy()
    tickets = tickets.reset_index(drop=True)

    print("Readable tickets:", len(tickets))
    print("Few-shot examples:", len(examples))

    weak_prompt = (
        "TICKET CLASSIFIER. Classify the ticket."
    )

    strong_prompt = """
TICKET CLASSIFIER

You are an expert customer support ticket classifier.

Task: Read the ticket and classify it into exactly one of these four allowed labels:
billing, signal, plan_change, cancellation.

Respond with only the label.
Do not create new labels.
Choose the single best matching category.
""".strip()

    few_shot_examples = "\n\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in examples.iterrows()
    )

    few_shot_prompt = (
        strong_prompt
        + "\n\nHere are 13 examples:\n\n"
        + few_shot_examples
    )

    weak_predictions, weak_recovered = run_classifier(
        tickets, weak_prompt
    )

    zero_predictions, zero_recovered = run_classifier(
        tickets, strong_prompt
    )

    few_predictions, few_recovered = run_classifier(
        tickets, few_shot_prompt
    )

    report_results(
        "WEAK PROMPT",
        weak_predictions,
        tickets,
        weak_recovered
    )

    report_results(
        "STRONG ZERO-SHOT",
        zero_predictions,
        tickets,
        zero_recovered
    )

    report_results(
        "FEW-SHOT",
        few_predictions,
        tickets,
        few_recovered
    )

    # Save the required classification output.
    output = pd.DataFrame({
        "ticket_id": tickets["ticket_id"],
        "true_category": tickets["true_category"],
        "zero_shot": zero_predictions,
        "few_shot": few_predictions
    })

    Path("outputs").mkdir(exist_ok=True)
    output.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    print("\nOUTPUT SAVED: outputs/ticket_classification.csv")

    # Show the tickets that few-shot classified incorrectly.
    wrong = output[
        output["few_shot"] != output["true_category"]
    ]

    print("\nFEW-SHOT INCORRECT PREDICTIONS:")
    print(wrong.to_string(index=False))


if __name__ == "__main__":
    main()
