input_str = input()  # 例如用户输入 "1 1"
numbers = input_str.split()  # 默认按空格分割，得到 ['1', '1']

# 转换为整数
a, b = map(int, numbers)  # a = 1, b = 1
def add(a,b):
    return a + b
print(add(int(a), int(b)))