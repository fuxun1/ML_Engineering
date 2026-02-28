#网页数据抓取

from bs4 import BeautifulSoup

#以只读模式打开一个html文件并用BeautifulSoup解析，返回一个可以查找标签的HTML对象
page = BeautifulSoup(open(html_path,'r'))
#找到所有class="list-card-link"的a标签，提取它们的href，组成一个列表
links = [a['href'] for a in page.find_all('a','list-card-link')]
#从链接中提取出“房源ID”
ids = [l.split('/')[-2].split('_')[0] for l in links]