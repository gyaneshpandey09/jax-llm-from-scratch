"""Make TinyStories-10percent.txt (the first 10% of stories) from TinyStories-train.txt."""

from pathlib import Path

input_file = Path('TinyStories-train.txt')
output_file = Path('TinyStories-10percent.txt')

# Read the entire file (it's ~1.7-2 GB, should be fine on your M3 with 24GB RAM)
with open(input_file, 'r', encoding='utf-8') as f:
    text = f.read()

# Split into individual stories
stories = text.split('<|endoftext|>')

# Remove empty entries and clean
stories = [story.strip() for story in stories if story.strip()]

print(f"Total stories found: {len(stories)}")

# Take first 1/10th (or exactly ~211949 stories)
num_stories = len(stories) // 10
selected_stories = stories[:num_stories]

print(f"Selected {num_stories} stories for the smaller file")

# Re-join with the delimiter and add it at the end of each story
small_text = '<|endoftext|>'.join(selected_stories) + '<|endoftext|>'

# Write to new file
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(small_text)

print(f"Successfully created {output_file}")
print(f"File size: {output_file.stat().st_size / (1024*1024):.1f} MB")