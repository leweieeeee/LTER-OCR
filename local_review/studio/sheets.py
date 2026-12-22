import argparse
import csv
import re
from datetime import date
from io import BytesIO
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


ALIASES = (
    ('DATE', 'SURVEY_DATE'),
    ('SITE', 'SITE_CODE'),
    ('VIS', 'VISIBILITY', 'VISIBILITY_M'),
    ('TRANSECT', 'TRANSECT_NUMBER', 'TR'),
    ('SIDE', 'DIRECTION', 'SIDE_N_OR_S'),
    ('QUAD', 'QUADRAT'),
    ('SP_CODE', 'SPECIES_CODE', 'SPECIES', 'CODE'),
    ('SIZE', 'LENGTH'),
    ('WET_WT', 'WET_WEIGHT'),
    ('PLANT', 'PLANT_TAG', 'TAG'),
    ('NEW', 'NEW_TAG'),
    ('OLD', 'OLD_TAG'),
    ('F_1M', 'FRONDS_1M', 'FROND_1M'),
    ('F_SFC', 'FRONDS_SFC', 'FROND_SFC'),
    ('SFC_LONG', 'SFC_LENGTH'),
    ('MEAN_F', 'MEAN_FROND'),
    ('DIST', 'DISTANCE', 'DISTANCE_M'),
    ('C_P_T', 'C_P_T_M'),
    ('OBS_CODE', 'OBSERVER_CODE', 'INVESTIGATOR'),
    ('NOTES', 'NOTE'),
    ('SUBSTRTE', 'SUBSTRATE'),
)

NUMBER_FIELDS = {
    'YEAR', 'MONTH', 'TRANSECT', 'QUAD', 'COUNT', 'SIZE', 'WET_WT', 'VIS',
    'DIST', 'DISTANCE', 'DISTANCE_M', 'F_1M', 'F_SFC', 'SFC_LONG', 'SFC_LENGTH',
    'MEAN_F', 'MEAN_FROND', 'DEPTH', 'AREA', 'SAND_DEPTH', 'POSITION',
}
DATE_FIELDS = {'DATE', 'SURVEY_DATE', 'DATE_COLLECTED', 'DATE_SORTED'}
KEY_PATTERN = re.compile(r'(0|[1-9]\d*):(0|[1-9]\d*)\Z')
NUMBER_PATTERN = re.compile(r'-?(?:0|[1-9]\d*)(?:\.\d+)?\Z')
DATE_PATTERN = re.compile(r'(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})\Z')
ILLEGAL_CHARACTERS = re.compile(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]')


def normalized_name(value):
    return re.sub(r'[^A-Z0-9]+', '_', value.strip().upper()).strip('_')


def clean_value(value):
    value = value.strip()
    return '' if value in {'-', '–', '—', '−'} else value


def csv_encoding(path):
    with path.open('rb') as handle:
        prefix = handle.read(4)
    if prefix.startswith((b'\xff\xfe', b'\xfe\xff')):
        return 'utf-16'
    return 'utf-8-sig'


def read_csv_header(path):
    try:
        with path.open('r', encoding=csv_encoding(path), newline='') as handle:
            return next(csv.reader(handle))
    except UnicodeDecodeError:
        with path.open('r', encoding='cp1252', newline='') as handle:
            return next(csv.reader(handle))


def source_columns(headers, source_headers):
    source = {}
    for index, name in enumerate(source_headers):
        key = normalized_name(name)
        if key and key in source:
            raise ValueError(f'Duplicate source column: {name}')
        if key:
            source[key] = index
    columns = []
    for name in headers:
        key = normalized_name(name)
        if key in source:
            columns.append(source[key])
            continue
        aliases = next((group for group in ALIASES if key in group), ())
        matches = [source[alias] for alias in aliases if alias in source]
        columns.append(matches[0] if len(matches) == 1 else None)
    return columns


def read_sheet(run: Path, schema: Path) -> tuple[list[str], list[list[str]]]:
    headers = read_csv_header(schema)
    if not headers or any(not name.strip() for name in headers):
        raise ValueError('The schema must have nonempty column headers')
    records = run / 'records_7_final.csv'
    try:
        with records.open('r', encoding=csv_encoding(records), newline='') as handle:
            return project_records(headers, csv.reader(handle))
    except UnicodeDecodeError:
        with records.open('r', encoding='cp1252', newline='') as handle:
            return project_records(headers, csv.reader(handle))


def project_records(headers, reader):
    source_headers = next(reader, None)
    if not source_headers:
        raise ValueError('The final records file must have a header')
    columns = source_columns(headers, source_headers)
    rows = []
    for row in reader:
        if len(row) != len(source_headers):
            raise ValueError('A final record has a different number of fields than its header')
        values = []
        for header, index in zip(headers, columns):
            value = clean_value(row[index]) if index is not None else ''
            parsed = excel_date(value) if normalized_name(header) in DATE_FIELDS else None
            if parsed:
                day, _ = parsed
                value = f'{day.month}/{day.day}/{day.year}'
            values.append(value)
        rows.append(values)
    return headers, rows


def excel_date(value):
    match = DATE_PATTERN.fullmatch(value)
    if not match:
        return None
    month, day, year = match.groups()
    year_number = int(year)
    if len(year) == 2:
        year_number += 2000 if year_number <= 68 else 1900
    try:
        parsed = date(year_number, int(month), int(day))
    except ValueError:
        return None
    return parsed, 'm/d/yyyy'


def write_text(cell, value):
    if len(value) > 32767 or ILLEGAL_CHARACTERS.search(value):
        raise ValueError('Cell text exceeds Excel limits or contains invalid characters')
    cell.value = value
    cell.data_type = 's'


def write_value(cell, header, value, quad_size=False):
    value = clean_value(value)
    if not value:
        return
    name = normalized_name(header)
    if name in DATE_FIELDS:
        parsed = excel_date(value)
        if parsed:
            cell.value, cell.number_format = parsed
            return
    if name in NUMBER_FIELDS and NUMBER_PATTERN.fullmatch(value):
        digits = value.lstrip('-').replace('.', '')
        decimals = len(value.split('.')[1]) if '.' in value else 0
        if len(digits.lstrip('0')) <= 15 and decimals <= 15:
            cell.value = float(value) if '.' in value else int(value)
            decimals = max(2, decimals) if quad_size else decimals
            cell.number_format = '0' + ('.' + '0' * decimals if decimals else '')
            return
    write_text(cell, value)


def checked_edits(edits, row_count, column_count):
    if not isinstance(edits, dict):
        raise ValueError('Edits must be a mapping of row:column keys to strings')
    result = {}
    for key, value in edits.items():
        match = KEY_PATTERN.fullmatch(key) if isinstance(key, str) else None
        if not match or not isinstance(value, str):
            raise ValueError('Edits must use zero-based row:column keys and string values')
        row, column = map(int, match.groups())
        if row >= row_count or column >= column_count:
            raise ValueError(f'Edit outside the worksheet: {key}')
        result[row, column] = value
    return result


def checked_exclusions(excluded_rows, row_count):
    if excluded_rows is None:
        return set()
    if not isinstance(excluded_rows, list):
        raise ValueError('Excluded rows must be a list of original row indices')
    if any(type(index) is not int or not 0 <= index < row_count for index in excluded_rows):
        raise ValueError('Excluded rows must be valid zero-based original row indices')
    if len(set(excluded_rows)) != len(excluded_rows):
        raise ValueError('Excluded rows must not contain duplicates')
    return set(excluded_rows)


def export_xlsx(headers: list[str], rows: list[list[str]], edits: dict[str, str],
                excluded_rows: list[int] | None = None) -> bytes:
    if not headers or any(not isinstance(header, str) or not header.strip() for header in headers):
        raise ValueError('The worksheet must have nonempty column headers')
    excluded = checked_exclusions(excluded_rows, len(rows))
    if len(headers) > 16384 or len(rows) - len(excluded) > 1048575:
        raise ValueError('The worksheet exceeds Excel dimensions')
    if any(len(row) != len(headers) or any(not isinstance(value, str) for value in row) for row in rows):
        raise ValueError('Each row must contain one string per header')
    changes = checked_edits(edits, len(rows), len(headers))
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Observations'
    sheet.freeze_panes = 'A2'
    widths = [max(12, len(header) + 5) for header in headers]
    names = {normalized_name(header) for header in headers}
    quad = {'QUAD', 'SIDE', 'SIZE'}.issubset(names)
    for column, header in enumerate(headers, 1):
        cell = sheet.cell(1, column)
        write_text(cell, header)
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='24536D')
        cell.alignment = Alignment(vertical='center')
    sheet.row_dimensions[1].height = 23
    output_row = 2
    for row_index, row in enumerate(rows):
        if row_index in excluded:
            continue
        for column_index, original in enumerate(row):
            value = changes.get((row_index, column_index), original)
            write_value(sheet.cell(output_row, column_index + 1), headers[column_index], value,
                        quad and normalized_name(headers[column_index]) == 'SIZE')
            widths[column_index] = max(widths[column_index], len(clean_value(value)) + 2)
        output_row += 1
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = min(48, width)
    last_cell = f'{get_column_letter(len(headers))}{output_row - 1}'
    if output_row > 2 and len({header.casefold() for header in headers}) == len(headers):
        table = Table(displayName='ObservationsTable', ref=f'A1:{last_cell}')
        table.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True)
        sheet.add_table(table)
    else:
        sheet.auto_filter.ref = f'A1:{last_cell}'
    output = BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--schema', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    headers, rows = read_sheet(args.run, args.schema)
    data = export_xlsx(headers, rows, {})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as handle:
        handle.write(data)
    print(f'{args.output}: {len(rows)} rows, {len(headers)} columns')


if __name__ == '__main__':
    main()
