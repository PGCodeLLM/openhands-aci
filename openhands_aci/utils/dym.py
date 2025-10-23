import difflib
from typing import List
from collections import namedtuple


Range = namedtuple('Range', ['start', 'end'])
OpCode = namedtuple('OpCode', ['tag', 'a', 'b'])

def len_range(r: Range) -> int:
    return r.end - r.start


def get_str_w_line_number(snippet: str | List[str], start_number=0, one_indexed=False) -> str:
    if isinstance(snippet, list):
        snippet = "\n".join(snippet)
    output = ""
    for i, line in enumerate(snippet.splitlines(), start_number + int(one_indexed)):
        output += f"{i:2d}: {line}\n"
    return output


def lstrip_lines(source_lines):
    return [line.lstrip() for line in source_lines]


def get_op_codes(source_lines: List[str], search_lines: List[str], lstrip: bool = True) -> List[OpCode]:
    """
    Get a list of OpCode namedtuples describing how to turn a into b.
    """
    if lstrip:
        # Strip leading whitespace from all lines for comparison
        source_stripped = lstrip_lines(source_lines)
        search_stripped = lstrip_lines(search_lines)

    # Use difflib.SequenceMatcher to get detailed diff operations
    matcher = difflib.SequenceMatcher(None, source_stripped, search_stripped)

    op_codes = matcher.get_opcodes()

    op_codes = [
        OpCode(
            tag,
            Range(i1, i2),
            Range(j1, j2)
        )
        for tag, i1, i2, j1, j2 in op_codes
    ]

    return op_codes


def compute_ratio(source_lines: List[str], search_lines: List[str], source_range: Range, search_range: Range, merge_lines: bool = False, lstrip: bool = True) -> float:
    """
    Compute similarity ratio between two segments of lines defined by the given ranges.
    """
    source_segment = source_lines[source_range.start:source_range.end]
    search_segment = search_lines[search_range.start:search_range.end]
    if lstrip:
        source_segment = lstrip_lines(source_segment)
        search_segment = lstrip_lines(search_segment)
    if merge_lines:
        source_segment = "\n".join(source_segment)
        search_segment = "\n".join(search_segment)

    matcher = difflib.SequenceMatcher(None, source_segment, search_segment)
    return matcher.ratio()


def compute_edge_ratio(edge_ratio_begin, edge_ratio_end, imp_begin, imp_end):
    if edge_ratio_begin is not None:
        adj_begin_ratio = edge_ratio_begin * (1 - imp_begin)
    if edge_ratio_end is not None:
        adj_end_ratio = edge_ratio_end * (1 - imp_end)
    
    # average adj_begin_ratio and adj_end_ratio - ignore the one that is None in averaging - if both are None, set to 1.0
    edge_mean = 1.0
    if edge_ratio_begin is not None and edge_ratio_end is not None:
        edge_mean = (adj_begin_ratio + adj_end_ratio) / 2
    elif edge_ratio_begin is not None:
        edge_mean = adj_begin_ratio
    elif edge_ratio_end is not None:
        edge_mean = adj_end_ratio
    return edge_mean


def did_you_mean(source_lines: List[str], search_lines: List[str], threshold: float = 0.2, edge_threshold: float = 0.51, equal_merge_lines: bool = False, lstrip: bool = True) -> tuple[Range, tuple[float | None, float | None, float | None]] | None:
    op_codes = get_op_codes(source_lines, search_lines, lstrip=lstrip)

    eq_blocks_idx = [idx for idx, op in enumerate(op_codes) if op.tag == 'equal']

    if len(eq_blocks_idx) == 0:
        return None

    if not (eq_blocks_idx[0] <= 1 and eq_blocks_idx[-1] >= len(op_codes) - 2):  # TODO: convert this into an assert?
        return None

    output_range = None
    # defining these for outputting
    landmark_range_ratio = None
    edge_ratio_begin = None
    edge_ratio_end = None
    imp_begin = None
    imp_end = None
    landmark_range_a = Range(
        start=op_codes[eq_blocks_idx[0]].a.start,
        end=op_codes[eq_blocks_idx[-1]].a.end,
    )
    landmark_range_b = Range(
        start=op_codes[eq_blocks_idx[0]].b.start,
        end=op_codes[eq_blocks_idx[-1]].b.end,
    )
    landmark_range_ratio = compute_ratio(
        source_lines, search_lines,
        landmark_range_a, landmark_range_b,
        merge_lines=equal_merge_lines,
        lstrip=lstrip
    )
    if landmark_range_ratio < threshold:
        return None
    output_range = Range(start=landmark_range_a.start, end=landmark_range_a.end)

    # if that passes, let's look into replace at the beginning and end
    if op_codes[0].tag == 'replace':
        range_b = Range(start=op_codes[0].b.start, end=op_codes[0].b.end)
        range_a = Range(start=max(0, op_codes[0].a.end - (range_b.end - range_b.start)), end=op_codes[0].a.end)
        edge_ratio_begin = compute_ratio(
            source_lines, search_lines,
            range_a, range_b,
            merge_lines=True,
            lstrip=lstrip
        )
        # length of edge block / length of equal block
        imp_begin = (range_b.end - range_b.start) / ((range_b.end - range_b.start) + (landmark_range_b.end - landmark_range_b.start))
        # adjust the range start
        output_range = output_range._replace(start=range_a.start)

    if op_codes[-1].tag == 'replace':
        range_b = Range(start=op_codes[-1].b.start, end=op_codes[-1].b.end)
        range_a = Range(start=op_codes[-1].a.start, end=min(len(source_lines), op_codes[-1].a.start + (range_b.end - range_b.start)))
        edge_ratio_end = compute_ratio(
            source_lines, search_lines,
            range_a, range_b,
            merge_lines=True,
            lstrip=lstrip
        )
        # length of edge block / length of equal block
        imp_end = (range_b.end - range_b.start) / ((range_b.end - range_b.start) + (landmark_range_b.end - landmark_range_b.start))
        # adjust the range end
        output_range = output_range._replace(end=range_a.end)
    
    # compute and check against edge threshold
    edge_mean = compute_edge_ratio(edge_ratio_begin, edge_ratio_end, imp_begin, imp_end)
    if edge_mean < edge_threshold:
        return None

    return output_range, (landmark_range_ratio, edge_ratio_begin, edge_ratio_end), (imp_begin, imp_end)


if __name__ == "__main__":
    # Sample source code
    source_string = """    @staticmethod
    def _dask_finalize(results, array_func, array_args, dims, attrs, encoding):
        if isinstance(results, dict):  # persist case
            name = array_args[0]
            results = {k: v for k, v in results.items() if k[0] == name}
        data = array_func(results, *array_args)
        return Variable(dims, data, attrs=attrs, encoding=encoding)

    @property
    def values(self):
        return _as_array_or_item(self._data)

    @values.setter
    def values(self, values):
        self.data = values

    def to_base_variable(self):
        \"""Return this variable as a base xarray.Variable\"""
        return Variable(self.dims, self._data, self._attrs,
                        encoding=self._encoding, fastpath=True)

    to_variable = utils.alias(to_base_variable, 'to_variable')

    def to_index_variable(self):
        return IndexVariable(self.dims, self._data, self._attrs,
                             encoding=self._encoding, fastpath=True)

    to_coord = utils.alias(to_index_variable, 'to_coord')

    def to_index(self):
        return self.to_index_variable().to_index()

    def to_dict(self, data=True):
        item = {'dims': self.dims,
                'attrs': decode_numpy_dict_values(self.attrs)}
        if data:
            item['data'] = ensure_us_time_resolution(self.values).tolist()
        else:
            item.update({'dtype': str(self.dtype), 'shape': self.shape})
        return item
"""

    # Sample search string with some common lines (with different indentation)
    search_string = """def to_base_variable(self):
        return Variable(self.dims, self._data.array, self._attrs,
                        encoding=self._encoding, fastpath=True)

        if 
        additional
        to_variable = utils.alias(to_base_variable, 'too_variable')
"""

    print("Source Code:")
    print(get_str_w_line_number(source_string))

    print("\nSearch String:")
    print(get_str_w_line_number(search_string))

    # Split both strings into lines
    source_lines = source_string.splitlines()
    search_lines = search_string.splitlines()

    op_codes = get_op_codes(source_lines, search_lines)

    print("op codes:")
    print("=" * 40)
    for op_code in op_codes:
        print('{:7}   a[{}:{}] --> b[{}:{}] {!r:>8} --> {!r}'.format(
            op_code.tag, op_code.a.start, op_code.a.end, op_code.b.start, op_code.b.end,
            source_lines[op_code.a.start:op_code.a.end],
            search_lines[op_code.b.start:op_code.b.end])
        )

    print("DYM:")
    print("=" * 40)
    result = did_you_mean(source_lines, search_lines, threshold=.4, edge_threshold=.2)
    if result:
        dym_range, ratios = result

        print(dym_range)
        print(ratios)

        if dym_range:
            print(get_str_w_line_number(source_lines[dym_range.start:dym_range.end], start_number=dym_range.start))
        
        match_candidate = "\n".join(source_lines[dym_range.start: dym_range.end])
        print("match idx:", source_string.find(match_candidate))
    else:
        print("No DYM found.")
