import json
import nbformat as nbf
import re

def convert_py_to_ipynb(py_file_path, ipynb_file_path):
    # Python 파일 읽기
    with open(py_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 코드 셀과 마크다운 셀 분리
    cells = []
    
    # 주석을 마크다운으로 변환
    lines = content.split('\n')
    current_cell = []
    current_type = 'code'
    
    for line in lines:
        # 주석 라인 처리
        if line.strip().startswith('#'):
            # 이전 코드 셀이 있으면 저장
            if current_cell and current_type == 'code':
                cells.append(nbf.v4.new_code_cell('\n'.join(current_cell)))
                current_cell = []
            
            # 주석을 마크다운으로 변환
            markdown_text = line.lstrip('#').strip()
            if markdown_text:  # 빈 주석은 무시
                cells.append(nbf.v4.new_markdown_cell(markdown_text))
            current_type = 'markdown'
        else:
            # 코드 라인 처리
            if current_type == 'markdown':
                current_cell = []
            current_cell.append(line)
            current_type = 'code'
    
    # 마지막 코드 셀 처리
    if current_cell:
        cells.append(nbf.v4.new_code_cell('\n'.join(current_cell)))

    # 노트북 생성
    nb = nbf.v4.new_notebook(cells=cells)
    
    # 노트북 저장
    with open(ipynb_file_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)

if __name__ == '__main__':
    # 변환할 파일 경로 설정
    py_file_path = 'main.py'
    ipynb_file_path = 'main.ipynb'
    
    # 변환 실행
    convert_py_to_ipynb(py_file_path, ipynb_file_path)
    print(f'변환이 완료되었습니다. 생성된 파일: {ipynb_file_path}') 