import pandas as pd
import random

# Create a sample dataset with spam and ham emails
sample_data = {
    'v1': [],
    'v2': []
}

# Sample spam messages
spam_messages = [
    "Congratulations! You've won $1000! Click here now!",
    "FREE MONEY! No strings attached! Act now!",
    "URGENT: Your account will be closed! Call now!",
    "Limited time offer! Buy now and save 90%!",
    "You have inherited $5 million! Send your bank details!",
    "Win a free iPhone! Just pay shipping fee!",
    "You are our lucky winner! Claim your prize!",
    "Make money fast! Work from home opportunity!",
    "Free gift card! Click this link now!",
    "Your loan is approved! Pay only $1 processing fee!"
]

# Sample ham (non-spam) messages
ham_messages = [
    "Hi, can we schedule a meeting for tomorrow?",
    "Thanks for your help with the project yesterday.",
    "The report is ready for your review.",
    "Don't forget about the team lunch today.",
    "Could you send me the documents you mentioned?",
    "Happy birthday! Hope you have a great day!",
    "The meeting has been moved to 3 PM.",
    "Please confirm your attendance for the event.",
    "I'm running late for the conference call.",
    "The package has been delivered to your office."
]

# Create balanced dataset
for _ in range(50):
    sample_data['v1'].append('spam')
    sample_data['v2'].append(random.choice(spam_messages))

for _ in range(50):
    sample_data['v1'].append('ham')
    sample_data['v2'].append(random.choice(ham_messages))

# Create DataFrame and shuffle
df = pd.DataFrame(sample_data)
df = df.sample(frac=1).reset_index(drop=True)

# Save to CSV file
df.to_csv('data/spam_emails.csv', index=False, encoding='latin-1')

print(f"✅ Created sample dataset with {len(df)} entries")
print(f"   Spam messages: {len(df[df['v1'] == 'spam'])}")
print(f"   Ham messages: {len(df[df['v1'] == 'ham'])}")
print("   Saved to data/spam_emails.csv")