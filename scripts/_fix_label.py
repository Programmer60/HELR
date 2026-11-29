"""Fix the SyntaxWarning in generate_figures_v2.py by converting the
problematic label string to a raw string."""
path = 'scripts/generate_figures_v2.py'
with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

# The offending byte sequence: label='CostModel\_v2 Predicted'
# where \_ is a single backslash + underscore (invalid escape in Python 3.12+)
# We replace the whole line's label portion
old_label = "label='CostModel\\_v2 Predicted'"
new_label = "label=r'CostModel\\_v2 Predicted'"

if old_label in content:
    content = content.replace(old_label, new_label)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Fixed: replaced {repr(old_label)} -> {repr(new_label)}")
else:
    print("Pattern not found — inspecting nearby text:")
    idx = content.find('CostModel')
    print(repr(content[idx-5:idx+40]))
