# -*- coding: utf-8 -*-
"""在实验报告的四处"结论："后补写总结（约30字）。"""
import os
import shutil
import sys

import win32com.client as win32

DOC = r'C:\Users\Leona keke\Desktop\第2讲（下）实验报告（学号姓名）.doc'
BAK = os.path.join(os.environ['TEMP'], '实验报告_补总结前备份.doc')

SUMMARIES = [
    '使用switch语句判断答案选项，输出正确、错误及选项不存在的结果，熟悉了switch的语法特点。',
    '在for循环中使用continue语句，偶数时输出并跳过本次循环，理解了continue终止本次循环的作用。',
    '通过有参与无参print99重载方法打印乘法表，掌握了方法重载的定义与用法。',
    '本次实验通过getMin方法遍历数组取得最小值，掌握了获取一维数组最值的编程方法。',
]

shutil.copy2(DOC, BAK)

word = win32.Dispatch('Word.Application')
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(DOC, AddToRecentFiles=False)
    if doc.ReadOnly:
        print('ERROR: 文件被占用，以只读方式打开，未做修改')
        doc.Close(False)
        sys.exit(2)

    count = 0
    for p in doc.Paragraphs:
        if p.Range.Text.strip().endswith('结论：'):
            nxt = p.Next
            if nxt is not None and nxt.Range.Text.strip() == '':
                nxt.Range.InsertAfter(SUMMARIES[count])
                count += 1
    print('filled:', count)

    if count == len(SUMMARIES):
        doc.Save()
        print('saved ok')
    else:
        print('ERROR: 只找到 %d 处结论，未保存' % count)
    doc.Close(False)
finally:
    word.Quit()
