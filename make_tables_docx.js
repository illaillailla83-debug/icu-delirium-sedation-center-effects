// Generic renderer: tables.json -> Tables.docx (three-line journal tables, landscape)
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, AlignmentType,
        PageOrientation, BorderStyle, WidthType, PageBreak, ImageRun } = require("docx");
const sizeOf = (buf) => { const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); return { w, h }; };

const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const outPath = process.argv[3];

const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const line = { style: BorderStyle.SINGLE, size: 8, color: "000000" };
const CONTENT_W = 15840 - 1440 - 1440; // landscape letter, 1" margins -> 12960 DXA

function cell(text, width, opts = {}) {
  const runs = String(text).split("\n").map((t, i) => new Paragraph({
    alignment: opts.align || AlignmentType.LEFT,
    spacing: { before: 20, after: 20 },
    children: [new TextRun({ text: t, bold: !!opts.bold, size: 17, font: "Arial" })],
  }));
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    borders: { top: opts.top || none, bottom: opts.bottom || none, left: none, right: none },
    children: runs,
  });
}

function table(t) {
  const ncol = t.columns.length;
  const widths = t.widths ? t.widths.map(w => Math.round(w * CONTENT_W)) : t.columns.map((_, i) => Math.round(CONTENT_W * (i === 0 ? 0.3 : 0.7 / (ncol - 1))));
  const sum = widths.reduce((a, b) => a + b, 0); widths[ncol - 1] += CONTENT_W - sum;
  const header = new TableRow({ tableHeader: true, children: t.columns.map((c, i) => cell(c, widths[i], { bold: true, top: line, bottom: line, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })) });
  const rows = t.rows.map((r, ri) => new TableRow({
    children: r.map((v, i) => cell(v, widths[i], { bottom: ri === t.rows.length - 1 ? line : none, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, bold: t.boldRows && t.boldRows.includes(ri) })),
  }));
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths, rows: [header, ...rows] });
}

const children = [];
spec.tables.forEach((t, idx) => {
  children.push(new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: t.title, bold: true, size: 20, font: "Arial" })] }));
  if (t.image) {
    const buf = fs.readFileSync(t.image); const { w, h } = sizeOf(buf);
    const wi = (t.width_in || 6) * 96; const hi = wi * h / w;
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data: buf, transformation: { width: wi, height: hi } })] }));
  } else {
    children.push(table(t));
  }
  (t.notes || []).forEach(n => children.push(new Paragraph({ spacing: { before: 80 }, children: [new TextRun({ text: n, size: 16, font: "Arial" })] })));
  if (idx < spec.tables.length - 1) children.push(new Paragraph({ children: [new PageBreak()] }));
});

const doc = new Document({
  styles: { default: { document: { run: { font: "Arial", size: 18 } } } },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840, orientation: PageOrientation.LANDSCAPE }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    children,
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(outPath, b); console.log("wrote", outPath); });
