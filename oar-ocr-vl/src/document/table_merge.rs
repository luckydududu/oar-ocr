// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Merges tables continued on the next page.
//!
//! Ported to Rust and modified from PaddleX 3.8.0
//! `inference/pipelines/layout_parsing/merge_table.py`, whose merging logic is
//! adapted from MinerU. Differences from the reference:
//!
//! - Rows are cut out of the recognized HTML instead of a parsed tree, so the
//!   markup of both tables is kept verbatim.
//! - Continuation captions are read from the block content, and only from short
//!   text and title blocks. The reference looks for attributes that PaddleOCR-VL
//!   blocks do not have.
//! - Figures inside a table stay in the page as blocks here, so blocks within
//!   the table's box are ignored when looking at its neighbors.
//! - The cached page Markdown is updated together with the blocks.

use crate::document::page::{DocumentBlock, PageDocument};
use regex::Regex;
use std::collections::HashSet;
use std::ops::Range;
use std::sync::LazyLock;

/// Labels allowed between a table and the end of its page.
const FOLLOWING_LABELS: [&str; 6] = [
    "footer",
    "vision_footnote",
    "number",
    "footnote",
    "footer_image",
    "seal",
];
/// Labels allowed between the start of a page and its first table.
const LEADING_LABELS: [&str; 4] = ["header", "header_image", "number", "seal"];
const CAPTION_LABELS: [&str; 5] = [
    "text",
    "table_title",
    "figure_title",
    "paragraph_title",
    "doc_title",
];
/// Longer blocks are body text, not a "Table 2 (continued)" caption.
const MAX_CAPTION_CHARS: usize = 60;
const MAX_HEADER_ROWS: usize = 5;
/// Bounds spans written by a model, which the column count iterates over.
const MAX_SPAN: usize = 1000;

static TABLE_TAG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<(/?)(table|tr|td|th)\b([^>]*)>").expect("static regex"));
static ANY_TAG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<[^>]*>").expect("static regex"));
static SPAN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\b(colspan|rowspan)\s*=\s*["']?\s*(\d+)"#).expect("static regex")
});
static CONTINUATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bcontinued?\b|\bcont['‘’]d\b|[续續]表|[(（][续續][)）]|^[续續]|[续續]$")
        .expect("static regex")
});
static FIGURE_REFERENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"src="image_(\d+)\.png""#).expect("static regex"));

struct Cell {
    colspan: usize,
    rowspan: usize,
    /// Half-width text without whitespace, for header comparison.
    text: String,
}

struct Row {
    range: Range<usize>,
    cells: Vec<Cell>,
}

impl Row {
    fn columns(&self) -> usize {
        self.cells.iter().map(|cell| cell.colspan).sum()
    }
}

/// Merge tables that continue on the next page.
///
/// `pages` are consecutive pages of one document in order. The last table of a
/// page and the first table of the next page are merged when nothing but page
/// furniture lies between them, their widths differ by less than 10%, and their
/// column counts agree. Header rows repeated on the next page are dropped.
///
/// The first page's table block receives the content of the whole table. The
/// continuing blocks keep their position and get empty content (`Some("")`),
/// which tells them apart from tables that were not recognized (`None`). The
/// Markdown of each page changes accordingly. A pair is left alone when the
/// table cannot be located in the Markdown of either page, or when a page
/// carries a native DocLang transcript, so all exports of a page agree.
///
/// Rows moved from another page may refer to figures of that page. Their
/// `image_N.png` references become `page_P_image_N.png`, where `P` is the
/// 1-based position of the source page in `pages`.
pub fn merge_tables_across_pages(pages: &mut [PageDocument]) {
    // Back to front, so a table spanning several pages collapses into its first.
    for index in (1..pages.len()).rev() {
        let (before, after) = pages.split_at_mut(index);
        merge_pair(&mut before[index - 1], &mut after[0], index + 1);
    }
}

fn merge_pair(previous: &mut PageDocument, current: &mut PageDocument, page_number: usize) {
    let is_table = |block: &DocumentBlock| block.block_type == "table";
    let (Some(last), Some(first)) = (
        previous.blocks.iter().rposition(is_table),
        current.blocks.iter().position(is_table),
    ) else {
        return;
    };
    if [&*previous, &*current].iter().any(|page| {
        page.raw_output
            .as_deref()
            .is_some_and(|raw| crate::render::doclang::page_body(raw).is_some())
    }) {
        return;
    }
    let Some(merged) = merged_content(previous, last, current, first, page_number) else {
        return;
    };
    let old_previous = previous.blocks[last].content.as_deref().unwrap_or_default();
    let old_current = current.blocks[first].content.as_deref().unwrap_or_default();
    let (Ok(previous_markdown), Ok(current_markdown)) = (
        replace_table(
            previous.markdown.as_deref(),
            old_previous,
            &merged,
            |markdown, table| markdown.rfind(table),
        ),
        replace_table(
            current.markdown.as_deref(),
            old_current,
            "",
            |markdown, table| markdown.find(table),
        ),
    ) else {
        return;
    };
    previous.markdown = previous_markdown;
    current.markdown = current_markdown;
    previous.blocks[last].content = Some(merged);
    current.blocks[first].content = Some(String::new());
}

/// The content of the merged table, or `None` when the two do not belong together.
fn merged_content(
    previous: &PageDocument,
    last: usize,
    current: &PageDocument,
    first: usize,
    page_number: usize,
) -> Option<String> {
    let (table, next) = (&previous.blocks[last], &current.blocks[first]);
    let width = |page: &PageDocument, block: &DocumentBlock| {
        (block.bbox[2] - block.bbox[0]) * page.width.max(1) as f32
    };
    let (a, b) = (width(previous, table), width(current, next));
    if a <= 0. || b <= 0. || (a - b).abs() / a.min(b) >= 0.1 {
        return None;
    }
    if !previous.blocks[last + 1..]
        .iter()
        .all(|block| FOLLOWING_LABELS.contains(&block.block_type.as_str()) || inside(table, block))
        || !current.blocks[..first].iter().all(|block| {
            LEADING_LABELS.contains(&block.block_type.as_str())
                || is_continuation(block)
                || inside(next, block)
        })
    {
        return None;
    }

    let (html, next_html) = (table.content.as_deref()?, next.content.as_deref()?);
    let (rows, next_rows) = (parse_rows(html), parse_rows(next_html));
    let (last_row, _) = (rows.last()?, next_rows.first()?);
    let header = repeated_header_rows(&rows, &next_rows);
    let rows_match = next_rows.get(header).is_some_and(|row| {
        last_row.columns() == row.columns() || last_row.cells.len() == row.cells.len()
    });
    if total_columns(&rows) != total_columns(&next_rows) && !rows_match {
        return None;
    }

    let mut merged = html[..last_row.range.end].to_string();
    for row in &next_rows[header..] {
        merged.push_str(&FIGURE_REFERENCE.replace_all(
            &next_html[row.range.clone()],
            format!(r#"src="page_{page_number}_image_$1.png""#),
        ));
    }
    merged.push_str(&html[last_row.range.end..]);
    Some(merged)
}

fn inside(outer: &DocumentBlock, block: &DocumentBlock) -> bool {
    const TOLERANCE: f32 = 0.002;
    let (a, b) = (outer.bbox, block.bbox);
    a[0] <= b[0] + TOLERANCE
        && a[1] <= b[1] + TOLERANCE
        && a[2] >= b[2] - TOLERANCE
        && a[3] >= b[3] - TOLERANCE
}

fn is_continuation(block: &DocumentBlock) -> bool {
    CAPTION_LABELS.contains(&block.block_type.as_str())
        && block.content.as_deref().is_some_and(|text| {
            let text = text.trim();
            text.chars().count() <= MAX_CAPTION_CHARS && CONTINUATION.is_match(text)
        })
}

/// Rows of the outer table, in source order.
fn parse_rows(html: &str) -> Vec<Row> {
    fn close_cell(html: &str, row: Option<&mut Row>, open: &mut Option<usize>, end: usize) {
        if let (Some(row), Some(start)) = (row, open.take())
            && let Some(cell) = row.cells.last_mut()
        {
            cell.text = comparable_text(&html[start..end]);
        }
    }
    let mut rows = Vec::new();
    let mut row: Option<Row> = None;
    let mut cell_start = None;
    let mut depth = 0usize;
    for tag in TABLE_TAG.captures_iter(html) {
        let all = tag.get(0).expect("whole match");
        let closing = !tag[1].is_empty();
        let name = tag[2].to_ascii_lowercase();
        if name == "table" {
            if closing {
                depth = depth.saturating_sub(1);
            } else {
                depth += 1;
            }
            if closing && depth == 0 {
                close_cell(html, row.as_mut(), &mut cell_start, all.start());
                if let Some(mut open) = row.take() {
                    open.range.end = all.start();
                    rows.push(open);
                }
            }
            continue;
        }
        // A table nested in a cell belongs to the content of that cell.
        if depth > 1 {
            continue;
        }
        close_cell(html, row.as_mut(), &mut cell_start, all.start());
        match (name.as_str(), closing) {
            ("tr", false) => {
                if let Some(mut open) = row.take() {
                    open.range.end = all.start();
                    rows.push(open);
                }
                row = Some(Row {
                    range: all.start()..html.len(),
                    cells: Vec::new(),
                });
            }
            ("tr", true) => {
                if let Some(mut open) = row.take() {
                    open.range.end = all.end();
                    rows.push(open);
                }
            }
            (_, false) => {
                if let Some(open) = &mut row {
                    let mut cell = Cell {
                        colspan: 1,
                        rowspan: 1,
                        text: String::new(),
                    };
                    for span in SPAN.captures_iter(&tag[3]) {
                        let value = span[2].parse().unwrap_or(1).clamp(1, MAX_SPAN);
                        if span[1].eq_ignore_ascii_case("colspan") {
                            cell.colspan = value;
                        } else {
                            cell.rowspan = value;
                        }
                    }
                    open.cells.push(cell);
                    cell_start = Some(all.end());
                }
            }
            _ => {}
        }
    }
    close_cell(html, row.as_mut(), &mut cell_start, html.len());
    rows.extend(row);
    rows
}

fn comparable_text(html: &str) -> String {
    html_escape::decode_html_entities(&ANY_TAG.replace_all(html, ""))
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| match c {
            '\u{ff01}'..='\u{ff5e}' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
            _ => c,
        })
        .collect()
}

/// Column count with column and row spans laid out on the grid.
fn total_columns(rows: &[Row]) -> usize {
    let mut occupied = HashSet::new();
    let mut total = 0;
    for (index, row) in rows.iter().enumerate() {
        let mut column = 0;
        for cell in &row.cells {
            while occupied.contains(&(index, column)) {
                column += 1;
            }
            for r in index..(index + cell.rowspan).min(rows.len()) {
                occupied.extend((column..column + cell.colspan).map(|c| (r, c)));
            }
            column += cell.colspan;
            total = total.max(column);
        }
    }
    total
}

/// Number of identical rows both tables start with.
fn repeated_header_rows(rows: &[Row], next: &[Row]) -> usize {
    rows.iter()
        .zip(next)
        .take(MAX_HEADER_ROWS)
        .take_while(|(a, b)| {
            a.cells.len() == b.cells.len()
                && a.cells
                    .iter()
                    .zip(&b.cells)
                    .all(|(a, b)| a.text == b.text && a.colspan == b.colspan)
        })
        .count()
}

/// Replace one table in rendered Markdown, or drop its paragraph when the new
/// content is empty. Fails when no known rendering of the table is present.
fn replace_table(
    markdown: Option<&str>,
    old: &str,
    new: &str,
    find: for<'a> fn(&'a str, &'a str) -> Option<usize>,
) -> Result<Option<String>, ()> {
    let Some(markdown) = markdown else {
        return Ok(None);
    };
    let renderings: [fn(&str) -> String; 3] = [
        str::to_string,
        crate::render::markdown::centered_table,
        crate::render::markdown::strip_table_envelope,
    ];
    let (start, end, render) = renderings
        .into_iter()
        .find_map(|render| {
            let rendered = render(old);
            find(markdown, &rendered).map(|start| (start, start + rendered.len(), render))
        })
        .ok_or(())?;
    let (before, after) = (&markdown[..start], &markdown[end..]);
    if !new.is_empty() {
        return Ok(Some(format!("{before}{}{after}", render(new))));
    }
    // Chunks are joined by a blank line, and a table may start with a newline.
    let before = before.trim_end_matches('\n');
    let after = after.strip_prefix("\n\n").unwrap_or(after);
    let separator = if before.is_empty() || after.is_empty() {
        ""
    } else {
        "\n\n"
    };
    Ok(Some(format!("{before}{separator}{after}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "<tr><td>Item</td><td>Value</td></tr>";

    fn block(label: &str, content: &str) -> DocumentBlock {
        DocumentBlock {
            block_type: label.into(),
            bbox: [0.1, 0.1, 0.9, 0.9],
            angle: None,
            content: Some(content.into()),
        }
    }

    fn table(rows: &str) -> DocumentBlock {
        block("table", &format!("<table>{rows}</table>"))
    }

    fn row(name: &str) -> String {
        format!("<tr><td>{name}</td><td>1</td></tr>")
    }

    fn page(blocks: Vec<DocumentBlock>) -> PageDocument {
        // Blocks beside the table lie outside its box.
        let blocks = blocks
            .into_iter()
            .map(|mut b| {
                if b.block_type != "table" {
                    b.bbox = [0.1, 0.92, 0.9, 0.96];
                }
                b
            })
            .collect();
        let page = PageDocument::default()
            .with_blocks(blocks)
            .with_size(1000, 1400);
        let markdown = page.render_markdown();
        page.with_markdown(markdown)
    }

    fn contents(pages: &[PageDocument]) -> Vec<&str> {
        pages
            .iter()
            .flat_map(|p| &p.blocks)
            .filter(|b| b.block_type == "table")
            .map(|b| b.content.as_deref().unwrap())
            .collect()
    }

    fn merges(previous: Vec<DocumentBlock>, current: Vec<DocumentBlock>) -> bool {
        let mut pages = [page(previous), page(current)];
        let before = serde_json::to_value(&pages).unwrap();
        merge_tables_across_pages(&mut pages);
        let merged = contents(&pages).contains(&"");
        assert_eq!(merged, serde_json::to_value(&pages).unwrap() != before);
        merged
    }

    #[test]
    fn a_table_over_many_pages_collapses_into_the_first() {
        let mut pages: Vec<_> = (0..12)
            .map(|i| {
                page(vec![
                    block("header", "Manual"),
                    table(&format!("{HEAD}{}", row(&format!("r{i}")))),
                    block("number", &i.to_string()),
                ])
            })
            .collect();
        pages[0].blocks.insert(0, block("text", "Before"));
        pages[11].blocks.push(block("text", "After"));
        for index in [0, 11] {
            pages[index].markdown = Some(pages[index].render_markdown());
        }
        merge_tables_across_pages(&mut pages);

        let rows: String = (0..12).map(|i| row(&format!("r{i}"))).collect();
        let whole = format!("<table>{HEAD}{rows}</table>");
        let contents = contents(&pages);
        assert_eq!(contents[0], whole);
        assert!(contents[1..].iter().all(|c| c.is_empty()));
        assert_eq!(pages[0].markdown, Some(format!("Before\n\n\n{whole}")));
        assert_eq!(pages[5].markdown.as_deref(), Some(""));
        assert_eq!(pages[11].markdown.as_deref(), Some("After"));
        for page in &pages {
            assert_eq!(page.markdown, Some(page.render_markdown()));
            assert_eq!(page.blocks[1].bbox[0], 0.1);
        }
        let json = pages[3].to_json();
        assert_eq!(json["blocks"][1]["content"], "");
        assert_eq!(json["markdown"], "");
    }

    #[test]
    fn only_the_facing_tables_are_merged() {
        let mut pages = [
            page(vec![table(&row("a")), table(&row("b"))]),
            page(vec![table(&row("c")), table(&row("d"))]),
        ];
        merge_tables_across_pages(&mut pages);
        assert_eq!(
            contents(&pages),
            [
                format!("<table>{}</table>", row("a")),
                format!("<table>{}{}</table>", row("b"), row("c")),
                String::new(),
                format!("<table>{}</table>", row("d")),
            ]
        );
        for page in &pages {
            assert_eq!(page.markdown, Some(page.render_markdown()));
        }
    }

    #[test]
    fn neighbors_decide_whether_a_table_continues() {
        let t = || table(&format!("{HEAD}{}", row("a")));
        for label in FOLLOWING_LABELS {
            assert!(merges(vec![t(), block(label, "x")], vec![t()]), "{label}");
        }
        for label in LEADING_LABELS {
            assert!(merges(vec![t()], vec![block(label, "x"), t()]), "{label}");
        }
        assert!(!merges(vec![t(), block("text", "x")], vec![t()]));
        assert!(!merges(vec![t()], vec![block("text", "x"), t()]));
        assert!(!merges(vec![t()], vec![block("text", "x")]));
        for caption in [
            "Table 2 (Continued)",
            "Table 2, cont'd",
            "续表 2",
            "表 2（续）",
            "表 2 續",
        ] {
            assert!(
                merges(vec![t()], vec![block("figure_title", caption), t()]),
                "{caption}"
            );
        }
        // Body text and unrelated words are not captions.
        for text in ["办理手续费用", "Discontinued parts", "表 3"] {
            assert!(!merges(vec![t()], vec![block("text", text), t()]), "{text}");
        }
        let long = format!("{} continued", "word ".repeat(20));
        assert!(!merges(vec![t()], vec![block("text", &long), t()]));
    }

    #[test]
    fn width_and_columns_must_agree() {
        let three = "<tr><td>a</td><td>b</td><td>c</td></tr>";
        assert!(!merges(vec![table(HEAD)], vec![table(three)]));
        // The grids differ, while the facing rows agree.
        assert!(merges(
            vec![table(&format!("{three}{}", row("a")))],
            vec![table(&row("b"))]
        ));
        // Row spans count toward the grid.
        let spanned = "<tr><td rowspan=\"2\">a</td><td colspan='2'>b</td></tr>\
                       <tr><td>c</td><td>d</td></tr>";
        assert_eq!(total_columns(&parse_rows(spanned)), 3);
        assert!(merges(vec![table(spanned)], vec![table(three)]));

        let mut narrow = table(HEAD);
        narrow.bbox[2] = 0.8;
        assert!(!merges(vec![table(HEAD)], vec![narrow]));
        assert!(!merges(vec![table(HEAD)], vec![block("table", "no rows")]));
        let mut unread = table("");
        unread.content = None;
        let mut pages = [page(vec![table(HEAD)]), page(vec![unread])];
        merge_tables_across_pages(&mut pages);
        assert_eq!(pages[1].blocks[0].content, None);
    }

    #[test]
    fn repeated_headers_ignore_width_spacing_and_cell_tags() {
        let a = parse_rows(
            "<table><thead><tr><th>Ｎｏ．</th><th>A &amp; B</th></tr></thead>\
             <tbody><tr><td>1</td><td>x</td></tr></tbody></table>",
        );
        let b = parse_rows("<tr><td>No.</td><td>A<br/> &amp;B</td></tr><tr><td>2</td><td>y</td>");
        assert_eq!(repeated_header_rows(&a, &b), 1);
        assert_eq!((a.len(), b.len(), b[1].cells.len()), (2, 2, 2));
        assert_eq!(b[1].cells[1].text, "y");
        let nested =
            parse_rows("<table><tr><td><table><tr><td>in</td></tr></table></td></tr></table>");
        assert_eq!((nested.len(), nested[0].cells.len()), (1, 1));
    }

    #[test]
    fn rows_join_the_body_and_figures_keep_their_page() {
        let figure =
            |n| format!(r#"<tr><td><img src="image_{n}.png" alt="Image" /></td><td>{n}</td></tr>"#);
        let mut figure_block = block("image", "");
        figure_block.content = None;
        let mut pages = [
            page(vec![block(
                "table",
                &format!("<table><tbody>{}</tbody></table>", figure(2)),
            )]),
            page(vec![table(&figure(1))]),
            page(vec![table(&figure(3))]),
        ];
        // A figure inside the table does not separate it from the page end.
        figure_block.bbox = [0.2, 0.2, 0.3, 0.3];
        pages[0].blocks.push(figure_block);
        merge_tables_across_pages(&mut pages);
        let content = contents(&pages)[0];
        let sources: Vec<_> = content
            .match_indices("src=")
            .map(|(at, _)| content[at + 5..].split('"').next().unwrap())
            .collect();
        assert_eq!(
            sources,
            ["image_2.png", "page_2_image_1.png", "page_3_image_3.png"]
        );
        assert!(content.ends_with("</td><td>3</td></tr></tbody></table>"));
    }

    #[test]
    fn markdown_follows_its_rendering_or_blocks_the_merge() {
        let centered =
            |rows: &str| crate::render::markdown::centered_table(&format!("<table>{rows}</table>"));
        let mut pages = [page(vec![table(&row("a"))]), page(vec![table(&row("b"))])];
        pages[0].markdown = Some(format!("# Title\n\n{}", centered(&row("a"))));
        pages[1].markdown = Some(format!("{}\n\nEnd", centered(&row("b"))));
        merge_tables_across_pages(&mut pages);
        assert_eq!(
            pages[0].markdown,
            Some(format!("# Title\n\n{}", centered(&(row("a") + &row("b")))))
        );
        assert_eq!(pages[1].markdown.as_deref(), Some("End"));

        for change in [
            |page: &mut PageDocument| page.markdown = Some("| b | 1 |".into()),
            |page: &mut PageDocument| page.raw_output = Some("<doclang></doclang>".into()),
        ] {
            let mut pages = [page(vec![table(&row("a"))]), page(vec![table(&row("b"))])];
            change(&mut pages[1]);
            let before = serde_json::to_value(&pages).unwrap();
            merge_tables_across_pages(&mut pages);
            assert_eq!(serde_json::to_value(&pages).unwrap(), before);
        }
        let mut pages = [page(vec![table(&row("a"))]), page(vec![table(&row("b"))])];
        pages.iter_mut().for_each(|page| page.markdown = None);
        merge_tables_across_pages(&mut pages);
        assert_eq!(contents(&pages)[1], "");
        assert!(pages.iter().all(|page| page.markdown.is_none()));
    }
}
