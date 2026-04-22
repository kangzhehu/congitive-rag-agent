import os
import re
import base64
from typing import List, Dict, Tuple, Optional

from markitdown import MarkItDown
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from src.models import ProcessedChunk


class DocumentProcessor:

    def __init__(self, llm=None, vision_model=None):
        """
        Args:
            llm: 用于表格摘要、实体提取的语言模型
            vision_model: 用于图片描述的多模态模型 (可选)
        """
        self.md_converter = MarkItDown()
        self.llm = llm
        self.vision_model = vision_model

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "；", ".", " "],
        )

    
    async def process_pipeline(self, file_path: str) -> List[ProcessedChunk]:
        ext = os.path.splitext(file_path)[1].lower()
        filename = os.path.basename(file_path)

        if ext in (".xlsx", ".xls", ".csv"):
            return await self._process_excel(file_path, filename)
        elif ext == ".pdf":
            return await self._process_pdf(file_path, filename)
        elif ext in (".png", ".jpg", ".jpeg", ".webp"):
            return await self._process_image(file_path, filename)
        else:
            return await self._process_general(file_path, filename)

   
    async def _process_pdf(self, file_path: str, filename: str) -> List[ProcessedChunk]:
        if settings.PDF_USE_PDFPLUMBER:
            try:
                return await self._process_pdf_with_pdfplumber(file_path, filename)
            except Exception as e:
                print(f"[WARN] pdfplumber 解析失败，回退 MarkItDown: {e}")

        return await self._process_pdf_markitdown(file_path, filename)

    async def _process_pdf_markitdown(
        self, file_path: str, filename: str
    ) -> List[ProcessedChunk]:
        chunks: List[ProcessedChunk] = []

        md_result = self.md_converter.convert(file_path)
        markdown_text = md_result.text_content

        text_sections, table_sections = self._separate_tables(markdown_text)

        for section in text_sections:
            chunks.extend(self._semantic_chunk_text(section, filename))

        for i, table in enumerate(table_sections):
            chunks.extend(await self._process_table(table, i, filename))

        chunks.extend(await self._extract_pdf_images(file_path, filename))
        return chunks

    async def _process_pdf_with_pdfplumber(
        self, file_path: str, filename: str
    ) -> List[ProcessedChunk]:
      
        import pdfplumber

        chunks: List[ProcessedChunk] = []
        tables_collected: List[Dict] = []
        text_sections: List[Dict] = []

        with pdfplumber.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                page_num = page_idx + 1

                # 1. 提取结构化表格
                try:
                    page_tables = page.find_tables() or []
                except Exception:
                    page_tables = []

                table_bboxes = []
                for t_idx, table in enumerate(page_tables):
                    try:
                        rows = table.extract()
                    except Exception:
                        continue
                    if not rows or not any(any(cell for cell in r) for r in rows):
                        continue
                    table_bboxes.append(table.bbox)
                    caption = self._pdfplumber_detect_caption(page, table.bbox)
                    tables_collected.append(
                        {
                            "rows": rows,
                            "caption": caption,
                            "page_num": page_num,
                            "table_index_on_page": t_idx,
                        }
                    )

                # 2. 正文: 提取所有词后过滤掉落在表格 bbox 内的词
                try:
                    all_words = page.extract_words(
                        keep_blank_chars=False, use_text_flow=True
                    ) or []
                except Exception:
                    all_words = []

                def _in_any_table(w: Dict) -> bool:
                    cx = (w["x0"] + w["x1"]) / 2
                    cy = (w["top"] + w["bottom"]) / 2
                    for bx0, btop, bx1, bbot in table_bboxes:
                        if bx0 <= cx <= bx1 and btop <= cy <= bbot:
                            return True
                    return False

                words = [w for w in all_words if not _in_any_table(w)]

                if not words:
                    continue

                # 3. 双栏检测与文本重排
                page_text = self._pdfplumber_words_to_text(words, page.width)
                if page_text.strip():
                    text_sections.append(
                        {
                            "content": page_text,
                            "header_path": f"page {page_num}",
                            "page_num": page_num,
                        }
                    )

        # 4. 正文切块 (复用现有语义切分)
        for section in text_sections:
            sub_chunks = self._semantic_chunk_text(section, filename)
            for c in sub_chunks:
                c.metadata["page_numbers"] = [section["page_num"]]
            chunks.extend(sub_chunks)

        # 5. 表格处理: 跨页合并 → 每个生成 markdown + structured_rows
        merged_tables = self._merge_pdfplumber_tables(tables_collected)
        for t_idx, t in enumerate(merged_tables):
            chunks.extend(
                await self._process_structured_table(t, t_idx, filename)
            )

        # 6. 图片 (仍用 PyMuPDF, 复用既有逻辑)
        chunks.extend(await self._extract_pdf_images(file_path, filename))
        return chunks

    @staticmethod
    def _pdfplumber_words_to_text(words: List[Dict], page_width: float) -> str:
       
        if not words:
            return ""

        mid_x = page_width / 2.0

        # 判断双栏: 左半区和右半区词数都 >= 总数 * 0.25
        left_count = sum(1 for w in words if w["x0"] < mid_x - 20)
        right_count = sum(1 for w in words if w["x0"] > mid_x + 20)
        total = len(words)
        is_two_col = (
            total >= 40
            and left_count >= total * 0.25
            and right_count >= total * 0.25
        )

        def _assemble(group: List[Dict]) -> str:
            group = sorted(group, key=lambda w: (round(w["top"] / 3), w["x0"]))
            lines: List[List[str]] = []
            line_tops: List[float] = []
            for w in group:
                if lines and abs(w["top"] - line_tops[-1]) < 3:
                    lines[-1].append(w["text"])
                else:
                    lines.append([w["text"]])
                    line_tops.append(w["top"])
            return "\n".join(" ".join(ln) for ln in lines)

        if is_two_col:
            left = [w for w in words if (w["x0"] + w["x1"]) / 2 < mid_x]
            right = [w for w in words if (w["x0"] + w["x1"]) / 2 >= mid_x]
            return _assemble(left) + "\n\n" + _assemble(right)

        return _assemble(words)

    @staticmethod
    def _pdfplumber_detect_caption(page, bbox) -> str:
        """表格上/下方 30px 范围内查找 '表X / Table X' 行作为 caption"""
        x0, top, x1, bottom = bbox
        try:
            above = page.within_bbox(
                (0, max(0, top - 30), page.width, top)
            ).extract_text() or ""
            below = page.within_bbox(
                (0, bottom, page.width, min(page.height, bottom + 30))
            ).extract_text() or ""
        except Exception:
            return ""

        for text in (above, below):
            for line in text.splitlines():
                line = line.strip()
                if re.match(r"^(表|Table|Tab\.?)\s*\d+", line, re.IGNORECASE):
                    return line
        return ""

    @staticmethod
    def _merge_pdfplumber_tables(tables: List[Dict]) -> List[Dict]:
        """相邻页同列数且第二张无独立表头 → 合并"""
        if len(tables) <= 1:
            return tables

        merged = [dict(tables[0])]
        for curr in tables[1:]:
            prev = merged[-1]
            prev_cols = len(prev["rows"][0]) if prev["rows"] else 0
            curr_cols = len(curr["rows"][0]) if curr["rows"] else 0

            same_cols = prev_cols == curr_cols and prev_cols > 0
            adjacent_page = curr["page_num"] == prev["page_num"] + 1
            no_caption = not curr.get("caption")

            if same_cols and adjacent_page and no_caption:
                prev["rows"] = prev["rows"] + curr["rows"]
                continue
            merged.append(dict(curr))
        return merged

    async def _process_structured_table(
        self, table: Dict, table_index: int, filename: str
    ) -> List[ProcessedChunk]:
        """
        把 pdfplumber 抽出的 structured rows 转成 chunks

        每个 chunk 始终携带:
          - markdown 形式的内容 (给向量检索看)
          - structured_rows 元数据 (给结构化问答/复核)
          - header row + caption (大表分片时都会复制一遍)
        """
        rows: List[List[Optional[str]]] = table["rows"]
        caption = table.get("caption") or ""
        page_num = table.get("page_num", 0)
        table_id = f"table_{table_index:03d}"

        # 规范化单元格
        norm_rows = [
            [(c or "").strip().replace("\n", " ") for c in row]
            for row in rows
        ]
        if not norm_rows:
            return []

        header_row = norm_rows[0]
        data_rows = norm_rows[1:] if len(norm_rows) > 1 else []

        def _to_md(hdr: List[str], body: List[List[str]]) -> str:
            cols = max(len(hdr), max((len(r) for r in body), default=0))
            hdr = hdr + [""] * (cols - len(hdr))
            lines = ["| " + " | ".join(hdr) + " |"]
            lines.append("|" + "|".join([" --- "] * cols) + "|")
            for r in body:
                r = r + [""] * (cols - len(r))
                lines.append("| " + " | ".join(r) + " |")
            return "\n".join(lines)

        chunks: List[ProcessedChunk] = []
        rows_per_chunk = 20
        needs_split = len(data_rows) > rows_per_chunk

        if needs_split:
            total_parts = (len(data_rows) + rows_per_chunk - 1) // rows_per_chunk
            for j in range(total_parts):
                batch = data_rows[j * rows_per_chunk : (j + 1) * rows_per_chunk]
                md = _to_md(header_row, batch)
                content = f"{caption}\n{md}" if caption else md
                chunks.append(
                    ProcessedChunk(
                        content=content,
                        chunk_type="table",
                        metadata={
                            "source_file": filename,
                            "header_path": caption or f"page {page_num}",
                            "table_id": f"{table_id}_part{j}",
                            "table_caption": caption,
                            "page_numbers": [page_num],
                            "chunk_index": j,
                            "total_chunks": total_parts,
                            "structured_rows": [header_row] + batch,
                            "has_entities": True,
                        },
                    )
                )
        else:
            md = _to_md(header_row, data_rows)
            content = f"{caption}\n{md}" if caption else md
            chunks.append(
                ProcessedChunk(
                    content=content,
                    chunk_type="table",
                    metadata={
                        "source_file": filename,
                        "header_path": caption or f"page {page_num}",
                        "table_id": table_id,
                        "table_caption": caption,
                        "page_numbers": [page_num],
                        "structured_rows": norm_rows,
                        "has_entities": True,
                    },
                )
            )

        # LLM 表格摘要
        if self.llm:
            full_md = _to_md(header_row, data_rows)
            summary = await self._generate_table_summary(full_md, caption)
            if summary:
                chunks.append(
                    ProcessedChunk(
                        content=summary,
                        chunk_type="table_summary",
                        metadata={
                            "source_file": filename,
                            "header_path": caption or f"page {page_num}",
                            "table_id": table_id,
                            "table_caption": caption,
                            "page_numbers": [page_num],
                            "is_summary_of": table_id,
                            "has_entities": False,
                        },
                    )
                )

        return chunks

    # ================================================================
    # 正文文本切块
    # ================================================================
    def _semantic_chunk_text(
        self, section: Dict, filename: str
    ) -> List[ProcessedChunk]:
        """
        语义分块 (Semantic Chunking)

        改进: 不再机械按固定大小切分，而是按语义边界切分。
        原理: 相邻句子的 Embedding 余弦相似度突然下降 → 语义断裂点 → 切分点

        优势:
          - 不会把一句话切断
          - 每个 chunk 语义完整
          - 检索时上下文更完整

        回退: 如果没有 embedding model 或文本太短，回退到固定大小切分
        """
        content = section["content"]
        header_path = section.get("header_path", "")

        if len(content.strip()) < 50:
            return []

        if len(content) > settings.CHUNK_SIZE:
            raw_chunks = self._semantic_split(content)
            if not raw_chunks:
                raw_chunks = self.text_splitter.split_text(content)
        else:
            raw_chunks = [content]

        return [
            ProcessedChunk(
                content=text,
                chunk_type="text",
                metadata={
                    "source_file": filename,
                    "header_path": header_path,
                    "chunk_index": i,
                    "total_chunks": len(raw_chunks),
                    "has_entities": self._estimate_entity_richness(text),
                },
            )
            for i, text in enumerate(raw_chunks)
            if text.strip()
        ]

    def _semantic_split(self, text: str) -> List[str]:
        """
        基于 Embedding 相似度的语义分块

        算法:
          1. 按句子拆分文本
          2. 计算相邻句子的 Embedding 余弦相似度
          3. 相似度 < 阈值 → 这里是语义断裂点
          4. 在断裂点切分，然后合并过小的块
        """
        if not self.llm:
            return []

        try:
            from sentence_transformers import SentenceTransformer
            # 尝试获取已加载的模型 (避免重复加载)
            import src.memory.manager as mgr
        except ImportError:
            return []

        # 按中英文句号分割
        sentences = re.split(r'(?<=[。！？.!?])\s*', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

        if len(sentences) <= 3:
            return []  # 句子太少，回退到固定切分

        try:
            # 尝试使用全局 embedding model
            from config import settings
            model = SentenceTransformer(settings.EMBEDDING_MODEL)
            embeddings = model.encode(sentences)

            import numpy as np
            # 计算相邻句子的余弦相似度
            similarities = []
            for i in range(len(embeddings) - 1):
                sim = np.dot(embeddings[i], embeddings[i+1]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i+1])
                )
                similarities.append(sim)

            # 找语义断裂点: 相似度低于均值 - 1 标准差
            mean_sim = np.mean(similarities)
            std_sim = np.std(similarities)
            threshold = mean_sim - std_sim

            # 在断裂点切分
            chunks = []
            current_chunk = [sentences[0]]
            current_len = len(sentences[0])

            for i, sim in enumerate(similarities):
                sentence = sentences[i + 1]
                # 断裂点 或 当前块已超过最大大小
                if sim < threshold or current_len > settings.CHUNK_SIZE:
                    chunks.append("".join(current_chunk))
                    current_chunk = [sentence]
                    current_len = len(sentence)
                else:
                    current_chunk.append(sentence)
                    current_len += len(sentence)

            if current_chunk:
                chunks.append("".join(current_chunk))

            # 合并过小的块 (< 100 字)
            merged = []
            for chunk in chunks:
                if merged and len(merged[-1]) < 100:
                    merged[-1] += chunk
                else:
                    merged.append(chunk)

            return merged if len(merged) > 1 else []

        except Exception:
            return []  # 出错则回退到固定切分

    @staticmethod
    def _estimate_entity_richness(text: str) -> bool:
        
        # 太短的文本不太可能有有价值的实体关系
        if len(text.strip()) < 80:
            return False

        # 规则1: 包含中文常见的关系动词 → 很可能有实体关系
        relation_verbs = [
            "属于", "隶属", "负责", "管理", "位于", "成立于",
            "收购", "投资", "合作", "担任", "毕业于", "就职于",
            "研发", "发布", "推出", "部署", "依赖", "包含",
            "导致", "引发", "影响", "支持", "提供", "使用",
            "报告给", "汇报", "领导", "创始人", "CEO", "CTO",
        ]
        if any(verb in text for verb in relation_verbs):
            return True

        # 规则2: 包含多个专有名词特征（大写字母连续、中文人名特征等）
        import re
        # 英文专有名词 (连续大写开头的词)
        proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        if len(proper_nouns) >= 2:
            return True

        # 规则3: 包含组织/地点/产品等后缀关键词
        entity_suffixes = [
            "公司", "集团", "部门", "团队", "大学", "研究院",
            "系统", "平台", "框架", "模型", "算法", "协议",
            "省", "市", "区", "国",
        ]
        suffix_count = sum(1 for s in entity_suffixes if s in text)
        if suffix_count >= 2:
            return True

        # 规则4: 包含数字+单位（可能是指标/数据实体）
        if re.search(r'\d+[\.\d]*\s*[%万亿美元人民币]', text):
            return True

        # 默认: 不提取（宁可漏掉一些，避免对纯描述段落浪费LLM调用）
        return False
   
    def _separate_tables(
        self, markdown_text: str
    ) -> Tuple[List[Dict], List[Dict]]:
        lines = markdown_text.split("\n")

        text_sections: List[Dict] = []
        table_sections: List[Dict] = []

        current_headers: Dict[int, str] = {}
        current_text: List[str] = []
        current_table: List[str] = []
        in_table = False
        last_col_count = 0

        def _header_path() -> str:
            return " > ".join(
                current_headers[k] for k in sorted(current_headers)
            )

        def _flush_text():
            if current_text:
                text_sections.append(
                    {"content": "\n".join(current_text), "header_path": _header_path()}
                )
                current_text.clear()

        def _flush_table():
            if current_table:
                table_sections.append({
                    "content": "\n".join(current_table),
                    "header_path": _header_path(),
                    "col_count": last_col_count,
                })
                current_table.clear()

        for line in lines:
            # 标题检测
            header_match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if header_match:
                level = len(header_match.group(1))
                current_headers[level] = header_match.group(2)
                for k in [k for k in current_headers if k > level]:
                    del current_headers[k]

            is_table_row = bool(re.match(r"^\|.*\|$", line.strip()))
            is_separator = bool(re.match(r"^\|[\s\-:|]+\|$", line.strip()))

            if is_table_row or is_separator:
                if not in_table:
                    _flush_text()
                    in_table = True
                current_table.append(line)
                if is_table_row and not is_separator:
                    last_col_count = line.count("|") - 1
            else:
                if in_table:
                    # 跨页标记检测（空行 / 页码行）
                    is_page_marker = (
                        line.strip() == ""
                        or line.strip().isdigit()
                        or bool(
                            re.match(
                                r"^[\s\-]*(?:page|页|P\.?)\s*\d+[\s\-]*$",
                                line.strip(),
                                re.IGNORECASE,
                            )
                        )
                    )
                    if is_page_marker:
                        continue  # 可能跨页，暂不结束
                    in_table = False
                    _flush_table()
                current_text.append(line)

        # 残余
        if in_table:
            _flush_table()
        _flush_text()

        # 合并跨页表格
        merged_tables = self._merge_split_tables(table_sections)
        return text_sections, merged_tables

    def _merge_split_tables(self, tables: List[Dict]) -> List[Dict]:
        """相邻 + 列数相同 + 后表无表头分隔符 → 合并"""
        if len(tables) <= 1:
            return tables

        merged = [tables[0]]
        for curr in tables[1:]:
            prev = merged[-1]
            if prev["col_count"] == curr["col_count"]:
                curr_lines = curr["content"].strip().split("\n")
                has_sep = any(
                    re.match(r"^\|[\s\-:|]+\|$", l.strip()) for l in curr_lines[:2]
                )
                if not has_sep:
                    merged[-1]["content"] += "\n" + curr["content"]
                    continue
            merged.append(curr)
        return merged

    
    # 表格专用处理
    async def _process_table(
        self, table_section: Dict, table_index: int, filename: str
    ) -> List[ProcessedChunk]:
        table_content = table_section["content"]
        table_id = f"table_{table_index:03d}"
        caption = self._detect_table_caption(table_section)

        chunks: List[ProcessedChunk] = []

        # 大表格分段（保留表头）
        if len(table_content) > 2000:
            sub_tables = self._split_large_table(table_content)
            for j, sub in enumerate(sub_tables):
                chunks.append(
                    ProcessedChunk(
                        content=sub,
                        chunk_type="table",
                        metadata={
                            "source_file": filename,
                            "header_path": table_section["header_path"],
                            "table_id": f"{table_id}_part{j}",
                            "table_caption": caption,
                            "chunk_index": j,
                            "total_chunks": len(sub_tables),
                            "has_entities": True,
                        },
                    )
                )
        else:
            chunks.append(
                ProcessedChunk(
                    content=table_content,
                    chunk_type="table",
                    metadata={
                        "source_file": filename,
                        "header_path": table_section["header_path"],
                        "table_id": table_id,
                        "table_caption": caption,
                        "has_entities": True,
                    },
                )
            )

        # LLM 生成表格摘要
        if self.llm:
            summary = await self._generate_table_summary(table_content, caption)
            if summary:
                chunks.append(
                    ProcessedChunk(
                        content=summary,
                        chunk_type="table_summary",
                        metadata={
                            "source_file": filename,
                            "header_path": table_section["header_path"],
                            "table_id": table_id,
                            "table_caption": caption,
                            "is_summary_of": table_id,
                            "has_entities": False,
                        },
                    )
                )

        return chunks

    def _split_large_table(self, table_content: str, rows_per_chunk: int = 20) -> List[str]:
        lines = table_content.strip().split("\n")
        header_lines: List[str] = []
        data_lines: List[str] = []
        found_sep = False

        for line in lines:
            if not found_sep:
                header_lines.append(line)
                if re.match(r"^\|[\s\-:|]+\|$", line.strip()):
                    found_sep = True
            else:
                data_lines.append(line)

        subs = []
        for i in range(0, len(data_lines), rows_per_chunk):
            batch = data_lines[i : i + rows_per_chunk]
            subs.append("\n".join(header_lines + batch))
        return subs or [table_content]

    def _detect_table_caption(self, table_section: Dict) -> str:
        hp = table_section.get("header_path", "")
        m = re.search(r"(表\s*\d+[.:：]?.+?)$", hp)
        if m:
            return m.group(1)
        lines = table_section["content"].strip().split("\n")
        if lines and re.match(r"^(表|Table|Tab\.?)\s*\d+", lines[0], re.IGNORECASE):
            return lines[0]
        return hp

    async def _generate_table_summary(self, table_content: str, caption: str) -> Optional[str]:
        prompt = (
            f"请用自然语言描述以下表格的内容，包括关键数据和趋势。\n\n"
            f"表格标题: {caption}\n"
            f"表格内容:\n{table_content[:1500]}\n\n"
            f"自然语言描述:"
        )
        try:
            result = await self.llm.ainvoke(prompt)
            return result.content
        except Exception:
            return None

    
    # 图片处理
    async def _extract_pdf_images(
        self, pdf_path: str, filename: str
    ) -> List[ProcessedChunk]:
        chunks: List[ProcessedChunk] = []
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(pdf_path)
            img_idx = 0
            for page_num in range(len(doc)):
                for img_info in doc[page_num].get_images(full=True):
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)
                    img_path = f"/tmp/{filename}_img_{img_idx:03d}.{base_image['ext']}"
                    with open(img_path, "wb") as f:
                        f.write(base_image["image"])

                    desc = await self._describe_image(img_path)
                    if desc:
                        chunks.append(
                            ProcessedChunk(
                                content=desc,
                                chunk_type="image_description",
                                metadata={
                                    "source_file": filename,
                                    "page_numbers": [page_num + 1],
                                    "image_path": img_path,
                                    "has_entities": True,
                                },
                            )
                        )
                    img_idx += 1
            doc.close()
        except Exception as e:
            print(f"[WARN] PDF 图片提取失败: {e}")
        return chunks

    async def _describe_image(self, image_path: str) -> Optional[str]:
        if not self.vision_model:
            return None
        try:
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            result = await self.vision_model.ainvoke([
                {"type": "text", "text": "描述这张图片的内容，如果是图表请说明数据和趋势。"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ])
            return result.content
        except Exception:
            return None

    async def _process_image(self, path: str, filename: str) -> List[ProcessedChunk]:
        desc = await self._describe_image(path)
        if not desc:
            return []
        return [
            ProcessedChunk(
                content=desc,
                chunk_type="image_description",
                metadata={"source_file": filename, "image_path": path, "has_entities": True},
            )
        ]


    # Excel
    async def _process_excel(self, file_path: str, filename: str) -> List[ProcessedChunk]:
        md_result = self.md_converter.convert(file_path)
        text_sections, table_sections = self._separate_tables(md_result.text_content)

        chunks: List[ProcessedChunk] = []
        for section in text_sections:
            chunks.extend(self._semantic_chunk_text(section, filename))
        for i, table in enumerate(table_sections):
            chunks.extend(await self._process_table(table, i, filename))
        return chunks

   
    # 通用
    async def _process_general(self, file_path: str, filename: str) -> List[ProcessedChunk]:
        md_result = self.md_converter.convert(file_path)
        text_sections, table_sections = self._separate_tables(md_result.text_content)

        chunks: List[ProcessedChunk] = []
        for section in text_sections:
            chunks.extend(self._semantic_chunk_text(section, filename))
        for i, table in enumerate(table_sections):
            chunks.extend(await self._process_table(table, i, filename))
        return chunks