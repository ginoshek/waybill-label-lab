import re


def words(s):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", s.casefold())
