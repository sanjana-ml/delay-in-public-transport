# ============================================================
#  4_generate_chart.py
#  Reads processed transit data and saves a bar chart image.
#  Uses only pandas and matplotlib — no other libraries needed.
# ============================================================

import sys                        # lets us exit the script early if something goes wrong
import pandas as pd               # used for reading the CSV and counting values
import matplotlib.pyplot as plt   # used for drawing and saving the chart


# ── Step 1: Try to open the CSV file ────────────────────────────────────────

FILE_NAME = "transport_data_processed.csv"  # the name of the file we want to read

try:                                         # "try" to run the next line …
    df = pd.read_csv(FILE_NAME)              # … read the CSV into a table called df
except FileNotFoundError:                    # … if the file is missing, do this instead:
    print("Error: transport_data_processed.csv not found. "
          "Make sure the file is in the same folder as this script.")  # friendly message
    sys.exit(1)                              # stop the script with error code 1


# ── Step 2: Check that the required column exists ───────────────────────────

REQUIRED_COLUMN = "Delay_Cause"             # the column name we need

if REQUIRED_COLUMN not in df.columns:       # check whether the column is in the table
    print("Error: Column '" + REQUIRED_COLUMN + "' was not found in the CSV.")  # describe the problem
    print("Columns that ARE in the file: " + str(list(df.columns)))             # show what IS there
    sys.exit(1)                              # stop the script with error code 1


# ── Step 3: Count how often each Delay_Cause appears ───────────────────────

counts = df[REQUIRED_COLUMN].value_counts()          # count each unique category
counts = counts.sort_values(ascending=False)          # biggest count first (top of chart)
categories = list(counts.index)                       # turn the category names into a plain list
values     = list(counts.values)                      # turn the counts into a plain number list
num_categories = len(categories)                      # how many unique delay causes exist


# ── Step 4: Set up the chart canvas ─────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 6))     # create a figure 10 inches wide and 6 inches tall
fig.patch.set_facecolor("white")            # make the outer background white
ax.set_facecolor("white")                   # make the plot area background white


# ── Step 5: Draw the horizontal bars ────────────────────────────────────────

BAR_COLOR = "#4682B4"                        # steel blue — a clean, professional colour

ax.barh(                                     # barh = horizontal bar chart
    categories,                              # y-axis: one bar per delay cause
    values,                                  # x-axis: the bar lengths (counts)
    color=BAR_COLOR,                         # fill every bar with steel blue
    edgecolor="white",                        # thin white border between bars and background
    linewidth=0.6                             # how thick that border line is
)


# ── Step 6: Add a data label at the end of every bar ────────────────────────

for i in range(len(categories)):             # loop over every bar one by one
    label_x = values[i]                      # horizontal position = right edge of the bar
    label_y = i                              # vertical position = centre of the bar
    label_text = str(values[i])              # convert the number to a string for display

    ax.text(                                 # draw a text label on the chart
        label_x + 0.3,                       # nudge slightly to the right of the bar end
        label_y,                             # line up with the centre of the bar
        label_text,                          # the count number to display
        va="center",                         # align text vertically to the bar centre
        ha="left",                           # text starts just after the bar tip
        fontsize=10,                         # readable but not too large
        color="#333333"                      # dark grey — softer than pure black
    )


# ── Step 7: Add gridlines, title, and axis labels ───────────────────────────

ax.xaxis.grid(                               # turn on vertical grid lines … wait
    True,                                    # actually we want horizontal-only lines
    linestyle="--",                          # dashed style looks lighter and cleaner
    linewidth=0.6,                           # thin line
    color="#cccccc",                         # light grey so the bars stand out
    alpha=0.7                                # slightly transparent
)
ax.set_axisbelow(True)                       # draw grid BEHIND the bars, not on top

ax.yaxis.grid(False)                         # turn off any vertical grid lines on y-axis

ax.set_title(                                # add a title above the chart
    "Delay Cause Distribution",              # the title text
    fontsize=16,                             # large enough to stand out
    fontweight="bold",                       # make it bold
    pad=14                                   # space between title and the chart area
)

ax.set_xlabel(                               # label for the horizontal axis
    "Number of Occurrences",                 # explains what the bar length means
    fontsize=12                              # slightly smaller than the title
)

ax.yaxis.set_tick_params(labelsize=10)       # set font size for the category names on y-axis
ax.xaxis.set_tick_params(labelsize=10)       # set font size for the numbers on x-axis


# ── Step 8: Remove unnecessary chart borders (spines) ───────────────────────

ax.spines["top"].set_visible(False)          # hide the line along the top edge
ax.spines["right"].set_visible(False)        # hide the line along the right edge
ax.spines["left"].set_visible(False)         # hide the line along the left (bars replace it)
ax.spines["bottom"].set_color("#cccccc")     # make the bottom line light grey


# ── Step 9: Give the longest bar a little breathing room ────────────────────

max_value = max(values)                      # find the largest count in our data
ax.set_xlim(0, max_value * 1.15)            # extend x-axis 15 % beyond the tallest bar


# ── Step 10: Save the chart as a PNG image ──────────────────────────────────

plt.tight_layout()                           # auto-adjust spacing so nothing is clipped

OUTPUT_FILE = "Delay_Analysis_Chart.png"     # the name we want for the saved image

plt.savefig(                                 # write the chart to disk
    OUTPUT_FILE,                             # file path / name
    dpi=300,                                 # 300 DPI = print quality
    bbox_inches="tight",                     # crop any extra whitespace around the chart
    facecolor="white"                        # keep the background white in the saved file
)

# Note: plt.show() is intentionally left out so the script works on servers
#       and environments without a screen (headless mode).

print("Chart saved to " + OUTPUT_FILE + " (" + str(num_categories) + " categories plotted).")