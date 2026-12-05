#!/usr/bin/env python3
"""P1 prompt pool (original templates written for this project; prompts only, continuations come from the target).
Extends the P0 lists with new topics and template variants so that cumulative continuation tokens reach ~2M with
prose ~90% (zh 60 / en 40), code ~5%, agent ~5%. Dev grows to 120 zh + 120 en using only the dev-only families of P0
(diary / speech / tale / sketch), with new topics; train never uses those families.
Lengths: prose n_predict 1024 (15% 1280) and prompts ask for explicit lengths, to cut the P0 length-cap share (38%).

usage: gen_prompts_p1.py <chat_template.jinja> <p0 prompt dir> <out_dir>
writes p1_train.jsonl (ids p#####, interleaved by category quota) and p1_dev.jsonl (ids q####, new dev only).
"""
import json, random, sys, os, collections
import jinja2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_prompts_p0 as P0

R = random.Random(20261206)

# ---------------------------------------------------------------- Chinese additions
ZH_PLACES2 = ["川藏公路边的小饭馆", "长江上的渡船", "胡同深处的四合院", "沿海的盐田", "东北的林区小站", "徽州的古村落", "茶山上的采茶人家",
              "工厂下班时的厂门口", "医院走廊的长椅", "老家的晒谷场", "城市边缘的废弃铁轨", "山脚下的温泉小镇", "夜班出租车的后座",
              "学校后门的小吃街", "初雪时的故宫", "渔港的拍卖市场", "边境口岸", "沙漠中的绿洲", "废弃的矿山", "江边的芦苇荡",
              "早高峰的地铁站", "乡村集市", "高楼里的天台花园", "海岛上的灯塔", "深山里的护林站", "老式理发店", "旧货市场",
              "大桥下的夜钓点", "台风前的海边", "春运时的长途汽车站", "葡萄园", "草原上的蒙古包", "古运河边", "雪山下的牧场"]
ZH_PREMISE2 = ["一个快递员发现自己每天派送的包裹里都有一张写给他的纸条", "一位老奶奶决定在八十岁时学会游泳",
               "两个素不相识的人在停电的电梯里度过了一个小时", "小镇的钟楼突然开始在午夜敲十三下",
               "一个画家只能画出别人梦里的景色", "一名实习医生在急诊室度过了他的第一个夜班",
               "一个少女收到了来自未来自己的一封信", "一家开了五十年的照相馆迎来最后一位顾客",
               "一名翻译在会议上发现双方都在说谎", "一个小男孩和他的机器人朋友离家出走",
               "一位船长在最后一次出海时遇到了大雾", "村里来了一个只会说外语的陌生人",
               "一个出租车司机载过的乘客都在同一天打来电话", "一封寄错的信改变了两个家庭",
               "一个守夜人每晚都和博物馆里的雕像说话", "一位老木匠为孙女打造最后一件家具",
               "一个失眠的人在凌晨三点的便利店里结识了店员", "一个乐队在解散前举行最后一场演出",
               "一位母亲第一次去看儿子工作的城市", "一个孩子在沙滩上捡到一只装着纸条的瓶子",
               "一座小岛上唯一的教师即将离开", "一个人开始收集陌生人遗落的钥匙",
               "一位气象员预报了一场谁都不相信的大雪", "两兄弟为了分家而回到老屋",
               "一个女孩每天在同一棵树下等一个人", "一位厨师在地震后的帐篷里为大家做饭",
               "一位登山者在暴风雪中被困在避难小屋", "一位老邮差的最后一天",
               "一个程序员发现自己写的代码在梦里运行", "一个小镇的电影院只放一部电影"]
ZH_LETTER2 = [("一位农民工", "留守在家的女儿", "城市的生活和回家的计划"), ("一位护士", "她照顾过的病人", "医院里的日日夜夜"),
              ("刚退休的父亲", "在国外工作的儿子", "家里的近况和自己的新爱好"), ("一位老教授", "他的最后一届研究生", "做学问与做人"),
              ("一个高三学生", "一年后的自己", "此刻的焦虑与希望"), ("一位乡村医生", "城里的老同学", "山村里的变化"),
              ("一位消防员", "他的妻子", "一次惊险的出警"), ("一个小女孩", "天上的爷爷", "家里的新鲜事"),
              ("一位远洋船员", "他的母亲", "海上的生活"), ("一位独居老人", "楼下的邻居小孩", "感谢与叮嘱")]
ZH_TRAVEL2 = ["喀纳斯湖", "婺源的油菜花田", "大理的洱海边", "平遥古城", "长白山天池", "三亚的海边", "张家界的山间", "九寨沟",
              "拉萨的八廓街", "洛阳的龙门石窟", "福建的土楼", "重庆的长江索道", "成都的老茶馆", "哈尔滨的中央大街",
              "乌镇的水巷", "丽江的古城", "额济纳的胡杨林", "西双版纳的雨林"]
ZH_PERSON2 = ["在高速收费站工作了十五年的收费员", "每天凌晨四点起床做包子的夫妻", "坚持义务修路的老人", "城市里的外卖骑手",
              "在博物馆做讲解员的大学生", "开了一辈子渡船的船工", "在海边捡垃圾的志愿者", "乡村邮递员", "社区里的修鞋匠",
              "养蜂的中年人", "在工地上做饭的阿姨", "村里的赤脚医生", "做了三十年夜班的护士", "在菜场里写对联的老先生",
              "守了一辈子灯塔的老人", "教聋哑孩子画画的老师"]
ZH_ISSUE2 = ["短视频是否正在改变我们的阅读方式", "人工智能会不会让写作失去意义", "为什么要保护方言", "是否应该延迟退休",
             "孩子是否应该有自己的零花钱", "城市里的流浪猫应该如何对待", "大学教育的目的是什么", "为什么要学习历史",
             "节俭在今天是否还是美德", "如何看待“躺平”", "乡村振兴需要年轻人回去吗", "为什么我们需要公共图书馆",
             "运动对心理健康的意义", "网络时代如何保护隐私", "传统节日应该如何过", "体育精神的真正含义"]
ZH_CONCEPT2 = [("中学生", "为什么月亮会有阴晴圆缺"), ("普通读者", "地震是怎么发生的"), ("老人", "怎样识别电信诈骗"),
               ("小学生", "植物为什么需要阳光"), ("普通读者", "通货膨胀是什么意思"), ("中学生", "声音是怎样传播的"),
               ("普通读者", "为什么会有时差"), ("孩子", "雪花为什么是六角形的"), ("普通读者", "人为什么会做梦"),
               ("中学生", "电是怎样从发电厂送到家里的"), ("普通读者", "抗生素为什么不能滥用"), ("小学生", "恐龙是怎么灭绝的")]
ZH_TITLE2 = ["那条回家的路", "奶奶的针线盒", "教室窗外的树", "父亲的背影", "雨中的车站", "童年的小河", "老街的黄昏",
             "母亲的菜园", "第一场雪", "院子里的葡萄架", "外公的旱烟袋", "毕业那年夏天", "家门口的小卖部", "冬天的炉火",
             "那盏台灯", "远方的来信", "老照相馆", "夜晚的星空", "小镇的电影院", "爷爷的老钟"]
ZH_SEED2 = ["傍晚的时候，村口的老槐树下总会聚着几个老人，他们摇着蒲扇，说着谁也记不清的往事。",
            "他把最后一箱书搬上了车，回头看了一眼这间住了十年的小屋。",
            "凌晨四点的菜市场已经灯火通明，卖鱼的王叔正把冰块一铲一铲地倒进水箱。",
            "那天放学的时候下起了大雨，我站在校门口，看着同学们一个个被家长接走。",
            "她第一次走进这座城市的时候，手里只有一个旧皮箱和一张写着地址的纸条。",
            "站台上的钟指向了十一点，最后一班火车还没有来。",
            "山路很窄，只容得下一个人走，两旁是密密的竹林。",
            "海风吹了一整夜，第二天清晨，沙滩上留下了许多贝壳和海草。"]
ZH_SENT2 = ["窗外的雨越下越大。", "炊烟从屋顶上升起来。", "孩子们在操场上奔跑。", "老人慢慢地走过石桥。", "夜色笼罩了整座小城。",
            "列车穿过了长长的隧道。", "院子里的花开了。", "他把信折好放进了口袋。"]
ZH_LEN = [300, 500, 600, 800, 1000]

# dev-only families: new topics (dev never shares families with train)
ZH_DEV_DIARY2 = ["搬进新家的第一个晚上", "带着小狗去打疫苗", "第一次参加马拉松", "和多年未见的老同学重逢", "陪爷爷去钓鱼",
                 "在异乡过春节", "第一次面试失败", "一次说走就走的短途旅行", "学会骑自行车的那天", "家里停电的夜晚",
                 "照顾生病的妹妹", "参加志愿者活动", "第一次领到工资", "在图书馆待了一整天", "送别好朋友出国"]
ZH_DEV_SPEECH2 = [("开学典礼", "新的起点"), ("退休欢送会", "感谢与传承"), ("植树节活动", "绿色的希望"), ("家长会", "陪伴孩子成长"),
                  ("读书节", "书香伴我行"), ("敬老院慰问活动", "温暖与陪伴"), ("班级毕业晚会", "青春不散场"), ("社区消防演练", "安全无小事")]
ZH_DEV_TALE2 = ["不会飞的小鸟", "爱唱歌的青蛙", "找妈妈的小象", "害怕下雨的蚂蚁", "会变颜色的小鱼", "想长高的小草",
                "丢了尾巴的小老鼠", "住在月亮上的兔子", "爱哭的小火车", "迷路的小企鹅"]
ZH_DEV_SCENE2 = ["午后的老茶馆", "春天的油菜花田", "下雪的胡同", "夜晚的渔港", "清晨的公园", "暴雨中的街道", "黄昏的城墙",
                 "集市散场之后", "山间的小火车站", "落叶满地的校园"]

# ---------------------------------------------------------------- English additions
EN_PLACES2 = ["a laundromat at midnight", "a hospital corridor before sunrise", "a ferry crossing a grey bay", "a hillside vineyard",
              "a bus depot in winter", "a village fair", "an empty football stadium", "a salt marsh at low tide", "a mountain hut in fog",
              "a school playground after the last bell", "a busy airport gate", "a roadside diner on a long highway",
              "a greenhouse in January", "a fish market at dawn", "a quiet suburban street after snowfall", "a canal lock in summer",
              "a railway bridge over a river", "an observatory on a cold night", "a flooded field after rain", "a city park at noon",
              "a used-record shop", "a small-town post office", "a pier at the end of the season", "a forest after a wildfire"]
EN_PREMISE2 = ["a woman finds her late father's unfinished crossword and decides to complete it",
               "a delivery driver keeps getting orders addressed to a house that burned down years ago",
               "a lighthouse is automated and its keeper has one last night on duty",
               "two rival bakers are snowed in together", "a child is convinced the moon follows her car",
               "a man returns a library book fifty years overdue", "an astronaut writes to her son from orbit",
               "a town votes on whether to flood its valley for a reservoir", "a mapmaker is asked to draw a city that never existed",
               "a retired piano teacher hears her old student on the radio", "a boy and his grandfather build a boat in a garage",
               "a nurse on the night shift befriends a patient who cannot sleep", "a stranger pays for everyone's coffee every Monday",
               "a ghost writer realises her client's memoir is about her", "a ferry breaks down halfway across a lake",
               "an orchard owner faces his first season alone", "a girl trains a crow to bring her small gifts",
               "a postman discovers a village where every house is empty but tidy", "a chess player loses to a child in the park",
               "two sisters clear out their mother's house", "a radio host receives a call from his younger self",
               "a beekeeper must move her hives before a storm", "a tailor makes one last suit", "a train is stopped by a herd of deer"]
EN_LETTER2 = [("a nurse", "the family of a patient she cared for", "the patient's last weeks"),
              ("a farmer", "his son who moved to the city", "the harvest and the changes on the farm"),
              ("a girl", "the author of her favourite book", "how the book helped her"),
              ("an astronaut", "her daughter", "what Earth looks like from orbit"),
              ("a retired coach", "the team he trained", "what the game taught them"),
              ("a widower", "his late wife", "the first year without her"),
              ("a student abroad", "her parents", "her first winter in a new country"),
              ("a firefighter", "a child he rescued", "courage and growing up")]
EN_TRAVEL2 = ["the Scottish Highlands", "a small Greek island", "the Norwegian fjords", "Kyoto in autumn", "the Atacama desert",
              "a train journey across Canada", "the coast of Portugal", "Iceland in winter", "a village in the Alps",
              "the markets of Marrakesh", "Patagonia", "the canals of Amsterdam"]
EN_PERSON2 = ["a school bus driver on her last route", "a man who repairs clocks in a basement shop", "a night-shift baker",
              "a park ranger in a quiet forest", "a woman who has delivered the mail in the same village for decades",
              "a retired sailor who teaches knots to children", "a hospital porter", "a street sweeper in an old city",
              "a farmer who keeps an orchard of rare apples", "a radio repairman", "a volunteer firefighter", "a lighthouse cook"]
EN_ISSUE2 = ["schools should start later in the morning", "cities should ban cars from their centres", "everyone should learn a second language",
             "social media has made us lonelier", "gardening should be taught in every school", "we should repair things instead of replacing them",
             "homework does more harm than good", "small towns deserve more investment", "art education matters as much as science",
             "we should all spend a week without screens each year", "public transport should be free", "zoos still have a place today"]
EN_CONCEPT2 = [("a curious teenager", "how earthquakes happen"), ("a general reader", "what inflation is"), ("a child", "why leaves change colour in autumn"),
               ("a general reader", "how the internet carries a message across the world"), ("a teenager", "why the moon has phases"),
               ("a general reader", "how antibiotics work and why resistance matters"), ("a child", "why snowflakes have six sides"),
               ("a general reader", "why time zones exist"), ("a teenager", "how electricity reaches our homes"),
               ("a general reader", "what happens in the brain when we dream")]
EN_TITLE2 = ["The Night Bus", "My Mother's Garden", "A Winter Without Snow", "The Boathouse", "The Long Walk to School",
             "Grandfather's Workshop", "The Summer We Moved", "Letters in a Drawer", "The Corner Shop", "The Old Piano",
             "A Field of Sunflowers", "The Last Day of School", "Lights Across the Water", "The Kitchen Radio"]
EN_SEED2 = ["The fog came in off the sea just after four, and by five the whole town had disappeared.",
            "He had driven past the farmhouse every day for twenty years before he finally stopped.",
            "The letter was addressed in a handwriting she had not seen since she was a child.",
            "On the last night of the fair, the lights went out all at once.",
            "The old man at the end of the pier fished every morning, though nobody had ever seen him catch anything.",
            "When the power failed, the whole street came out onto their doorsteps."]
EN_SENT = ["The kettle began to whistle.", "Snow covered the empty road.", "The ferry horn sounded twice.", "She opened the last box.",
           "The bell rang across the valley.", "Rain drummed on the tin roof."]
EN_LEN = [250, 400, 500, 700, 900]
EN_DEV_DIARY2 = ["a first visit to a new doctor", "a power cut that lasted all evening", "teaching a younger brother to swim",
                 "the day the family dog came home", "a long train journey alone", "the first snow of the year",
                 "a disappointing exam result", "volunteering at a food bank", "helping a neighbour move house",
                 "a day spent entirely in the library", "a surprise birthday party", "getting lost in a foreign city",
                 "the last day at an old job", "planting a vegetable garden", "a visit to a grandparent in hospital",
                 "a first driving lesson", "a quiet Sunday with nothing planned", "an argument with a close friend"]
EN_DEV_SPEECH2 = [("a school opening ceremony", "new beginnings"), ("a charity run", "running for others"), ("a library's anniversary", "what books give us"),
                  ("a hospital volunteers' dinner", "small acts of care"), ("a town festival", "community and tradition"),
                  ("a farewell for a teacher", "lessons that last"), ("a science fair", "curiosity"), ("a memorial bench unveiling", "remembering well")]
EN_DEV_TALE2 = ["a bird who cannot fly", "a frog who loves to sing", "an elephant looking for its mother", "an ant who is afraid of rain",
                "a fish that changes colour", "a blade of grass that wants to be tall", "a mouse who lost its tail", "a rabbit who lives on the moon",
                "a little train that cries", "a penguin who gets lost", "a bear who cannot sleep in winter", "a turtle who wants to race"]
EN_DEV_SCENE2 = ["an old teahouse in the afternoon", "a field of rapeseed in spring", "a snowy alley", "a fishing harbour at night",
                 "a park at dawn", "a street during a downpour", "a city wall at dusk", "a market after closing", "a small mountain station",
                 "a school yard covered in leaves", "a beach in November", "a bakery before opening"]

# ---------------------------------------------------------------- code / agent additions
CODE_TASKS3 = [("implement a trie with insert and prefix search", "实现一个支持插入和前缀查询的字典树"),
               ("parse a simple INI file into nested dictionaries", "把简单的 INI 文件解析成嵌套字典"),
               ("implement Dijkstra's shortest path on an adjacency list", "在邻接表上实现 Dijkstra 最短路径"),
               ("write a rate limiter using the token bucket algorithm", "用令牌桶算法写一个限流器"),
               ("convert a Roman numeral to an integer and back", "罗马数字与整数互相转换"),
               ("detect a cycle in a linked list", "判断链表是否有环"),
               ("implement a simple key-value store with a write-ahead log", "实现一个带预写日志的简单键值存储"),
               ("split a large file into chunks and compute a checksum for each", "把大文件分块并计算每块的校验和"),
               ("implement matrix multiplication with basic tiling", "实现带简单分块的矩阵乘法"),
               ("write a function to pretty-print a JSON value with indentation", "写一个按缩进格式化输出 JSON 的函数"),
               ("implement a producer-consumer queue with a bounded buffer", "实现有界缓冲区的生产者消费者队列"),
               ("compute the longest common subsequence of two strings", "计算两个字符串的最长公共子序列"),
               ("implement a debounce function", "实现一个防抖函数"),
               ("parse and evaluate a reverse Polish notation expression", "解析并计算逆波兰表达式"),
               ("walk a directory tree and report the ten largest files", "遍历目录树并找出最大的十个文件"),
               ("implement quicksort with a median-of-three pivot", "实现三数取中的快速排序")]
AGENT_ASK2 = [("Find all TODO comments in the repository and group them by file.", "找出仓库里所有的 TODO 注释，按文件分组列出。"),
              ("Check whether the service on port 8080 is running and restart it if not.", "检查 8080 端口上的服务是否在运行，没有的话重启它。"),
              ("Look up tomorrow's weather in Oslo and Rome and tell me which is better for a walk.", "查一下明天大连和厦门的天气，哪个更适合散步？"),
              ("Read package.json and list the outdated-looking dependencies.", "读一下 package.json，列出看起来过时的依赖。"),
              ("Search for the latest guidance on backing up a home NAS and summarise it.", "搜索一下家用 NAS 备份的最新建议并总结。"),
              ("Send a reminder email to alice@example.com about Friday's review.", "给 alice@example.com 发一封邮件，提醒她周五的评审。"),
              ("Find out which Python version is installed and whether pip works.", "看一下装的是哪个 Python 版本，pip 能不能用。"),
              ("Read logs/error.log and explain the most frequent error.", "读一下 logs/error.log，解释出现最多的错误。"),
              ("Compare the sizes of the build and dist folders.", "比较一下 build 和 dist 两个目录的大小。"),
              ("Search the web for three beginner-friendly hiking trails near Vancouver.", "搜索三条适合新手的杭州周边徒步路线。")]
AGENT_RESULT2 = [
    ("run_shell", {"cmd": "systemctl status nginx"}, "● nginx.service - A high performance web server\n   Active: failed (Result: exit-code) since Fri 09:12:03\n  Process: 1832 ExecStart=/usr/sbin/nginx (code=exited, status=1/FAILURE)\nnginx: [emerg] bind() to 0.0.0.0:80 failed (98: Address already in use)",
     ("nginx 为什么起不来？怎么处理？", "Why won't nginx start, and what should I do?")),
    ("read_file", {"path": "logs/error.log"}, "2026-12-01 10:02:11 ERROR db timeout after 30s (pool=8)\n2026-12-01 10:02:41 ERROR db timeout after 30s (pool=8)\n2026-12-01 10:05:03 WARN slow query 12.4s: SELECT * FROM orders WHERE status='open'\n2026-12-01 10:06:19 ERROR db timeout after 30s (pool=8)",
     ("这些日志说明了什么问题？", "What do these log lines tell us?")),
    ("search_web", {"query": "home composting basics", "k": 3}, "1. Balancing greens and browns in a compost bin\n2. Why compost smells and how to fix it\n3. Composting in small apartments: bokashi and worm bins",
     ("根据搜索结果，教我在家里堆肥。", "Using these results, teach me how to compost at home.")),
    ("get_weather", {"city": "Kunming", "unit": "c"}, "{\"city\": \"Kunming\", \"temp_c\": 16, \"condition\": \"sunny\", \"uv_index\": 9}",
     ("昆明今天出去玩要准备什么？", "What should I prepare for a day out in Kunming today?")),
    ("run_shell", {"cmd": "du -sh build dist node_modules"}, "1.2G\tbuild\n84M\tdist\n2.7G\tnode_modules",
     ("哪个目录最占空间，可以怎么清理？", "Which folder takes the most space and how can I clean up?")),
    ("read_file", {"path": "package.json"}, "{\n  \"name\": \"site\",\n  \"dependencies\": {\n    \"react\": \"^16.8.0\",\n    \"webpack\": \"^4.46.0\",\n    \"lodash\": \"^4.17.21\"\n  }\n}",
     ("这些依赖需要升级吗？", "Do these dependencies need upgrading?")),
]


def zh_train():
    out = []
    places = P0.ZH_PLACES + ZH_PLACES2
    for p in places:
        for _ in range(7):
            out.append(("zh_scene", f"写一段描写{p}在{R.choice(P0.ZH_TIMES)}的散文，注意{R.choice(P0.ZH_SENSE)}。大约{R.choice(ZH_LEN)}字。"))
    tm = ["写一个短篇故事的开头：{p}。", "以第一人称写一个短篇故事：{p}。要有细节和对话。", "写一篇两千字以内的小说，情节是：{p}。结尾要留有余味。",
          "以第三人称写一个约{n}字的故事：{p}。", "用日记体写一个故事：{p}。", "写一篇微型小说，情节是：{p}，不超过{n}字。"]
    for p in P0.ZH_PREMISE + ZH_PREMISE2:
        for t in tm:
            out.append(("zh_story", t.format(p=p, n=R.choice(ZH_LEN))))
    for a, b, c in P0.ZH_LETTER + ZH_LETTER2:
        out.append(("zh_letter", f"以{a}的口吻给{b}写一封信，谈谈{c}。"))
        out.append(("zh_letter", f"请以{a}的身份写一封给{b}的长信，语气真挚，内容涉及{c}。"))
        out.append(("zh_letter", f"{a}想对{b}说些心里话，请替他（她）写一封信，围绕{c}，大约{R.choice(ZH_LEN)}字。"))
    for p in P0.ZH_TRAVEL + ZH_TRAVEL2:
        out.append(("zh_travel", f"写一篇游记，记述你在{p}的一天，写出当地的风物和你的感受。"))
        out.append(("zh_travel", f"以散文的笔调写一篇关于{p}的游记，注重{R.choice(P0.ZH_SENSE)}。"))
        out.append(("zh_travel", f"写一篇约{R.choice(ZH_LEN)}字的旅行随笔，地点是{p}，要有人物和对话。"))
    for p in P0.ZH_PERSON + ZH_PERSON2:
        out.append(("zh_person", f"写一篇人物小记，刻画一位{p}。"))
        out.append(("zh_person", f"用细腻的笔触写一写{p}的一天。"))
        out.append(("zh_person", f"以旁观者的视角，写一篇关于{p}的散文。"))
        out.append(("zh_person", f"写一篇关于{p}的人物特写，大约{R.choice(ZH_LEN)}字。"))
        out.append(("zh_person", f"以{p}自己的口吻，讲讲他（她）的工作和生活。"))
        out.append(("zh_person", f"写一个以{p}为主角的小故事，要有一个转折。"))
    for p in P0.ZH_ISSUE + ZH_ISSUE2:
        out.append(("zh_essay", f"写一篇议论文，谈谈{p}。"))
        out.append(("zh_essay", f"围绕“{p}”这个问题，写一篇有观点、有论据的文章。"))
        out.append(("zh_essay", f"就“{p}”写一篇随笔，可以结合个人经历。"))
        out.append(("zh_essay", f"以“{p}”为题，写一篇约{R.choice(ZH_LEN)}字的评论。"))
    for a, c in P0.ZH_CONCEPT + ZH_CONCEPT2:
        out.append(("zh_explain", f"用通俗生动的语言向{a}解释{c}，不要用列表，写成连贯的文章。"))
        out.append(("zh_explain", f"写一篇科普短文，向{a}讲清楚{c}，大约{R.choice(ZH_LEN)}字，多用比喻。"))
    for t in P0.ZH_TITLE + ZH_TITLE2:
        out.append(("zh_memoir", f"以“{t}”为题，写一篇回忆性散文。"))
        out.append(("zh_memoir", f"写一篇题为《{t}》的散文，表达对往事的怀念。"))
        out.append(("zh_memoir", f"请以《{t}》为题写一篇记叙文，写出人物和细节。"))
        out.append(("zh_memoir", f"以《{t}》为题，写一篇约{R.choice(ZH_LEN)}字的抒情散文。"))
        out.append(("zh_memoir", f"以“{t}”为线索，写一篇关于亲情的散文。"))
        out.append(("zh_memoir", f"以《{t}》为题写一篇小说，时间跨度二十年。"))
    for s in P0.ZH_SEED + ZH_SEED2:
        out.append(("zh_continue", f"请接着下面这段文字往下写，保持原有的风格和语气：\n\n{s}"))
        out.append(("zh_continue", f"以下面这段话作为开头，续写一篇完整的短文：\n\n{s}"))
        out.append(("zh_continue", f"续写下面的段落，写到约{R.choice(ZH_LEN)}字：\n\n{s}"))
    for s in P0.ZH_SENT + ZH_SENT2:
        out.append(("zh_expand", f"把下面这句话扩写成一段{R.choice(ZH_LEN)}字左右的描写：{s}"))
        out.append(("zh_expand", f"以“{s}”开头，写一段场景描写。"))
    return out


def en_train():
    out = []
    for p in P0.EN_PLACES + EN_PLACES2:
        for _ in range(7):
            out.append(("en_scene", f"Write a descriptive passage about {p} {R.choice(P0.EN_TIMES)}, paying attention to {R.choice(P0.EN_SENSE)}. About {R.choice(EN_LEN)} words."))
    tm = ["Write the opening of a short story in which {p}.", "Write a first-person short story in which {p}. Include dialogue and concrete detail.",
          "Write a complete short story of under 1500 words in which {p}. End on a quiet note.",
          "Write a third-person story of about {n} words in which {p}.", "Tell, as a series of diary entries, a story in which {p}.",
          "Write a piece of flash fiction, under {n} words, in which {p}."]
    for p in P0.EN_PREMISE + EN_PREMISE2:
        for t in tm:
            out.append(("en_story", t.format(p=p, n=R.choice(EN_LEN))))
    for a, b, c in P0.EN_LETTER + EN_LETTER2:
        out.append(("en_letter", f"Write a heartfelt letter from {a} to {b}, about {c}."))
        out.append(("en_letter", f"Write a long, sincere letter in the voice of {a}, addressed to {b}, touching on {c}."))
        out.append(("en_letter", f"Imagine {a} finally writing to {b}. Write that letter, focused on {c}, in about {R.choice(EN_LEN)} words."))
    for p in EN_TRAVEL2:
        out.append(("en_travel", f"Write a travel essay about a day spent in {p}, with the sights, the people and how it felt."))
        out.append(("en_travel", f"Write a lyrical travel piece about {p}, paying attention to {R.choice(P0.EN_SENSE)}."))
        out.append(("en_travel", f"Write a travel diary entry of about {R.choice(EN_LEN)} words from {p}, including a conversation with a local."))
    for p in P0.EN_ISSUE + EN_ISSUE2:
        out.append(("en_essay", f"Write a persuasive essay arguing that {p}."))
        out.append(("en_essay", f"Write a thoughtful opinion piece on whether {p}."))
        out.append(("en_essay", f"Write a personal essay, drawing on everyday experience, about the idea that {p}."))
        out.append(("en_essay", f"Write a balanced column of about {R.choice(EN_LEN)} words on whether {p}."))
    for a, c in P0.EN_CONCEPT + EN_CONCEPT2:
        out.append(("en_explain", f"Explain to {a}, in friendly flowing prose without bullet points, {c}."))
        out.append(("en_explain", f"Write a short popular-science article for {a} on {c}, about {R.choice(EN_LEN)} words, using analogies."))
    for t in P0.EN_TITLE + EN_TITLE2:
        out.append(("en_memoir", f"Write a reflective personal essay titled \"{t}\"."))
        out.append(("en_memoir", f"Write a memoir-style piece called \"{t}\" about a memory from childhood."))
        out.append(("en_memoir", f"Write a short narrative essay titled \"{t}\", rich in sensory detail."))
        out.append(("en_memoir", f"Write a lyrical essay of about {R.choice(EN_LEN)} words titled \"{t}\"."))
        out.append(("en_memoir", f"Using \"{t}\" as a thread, write an essay about family."))
        out.append(("en_memoir", f"Write a short story titled \"{t}\" that spans twenty years."))
    for s in P0.EN_SEED + EN_SEED2:
        out.append(("en_continue", f"Continue the following passage in the same style and voice:\n\n{s}"))
        out.append(("en_continue", f"Use this sentence as the opening line of a complete short piece:\n\n{s}"))
        out.append(("en_continue", f"Continue this passage for about {R.choice(EN_LEN)} words:\n\n{s}"))
    for s in EN_SENT:
        out.append(("en_expand", f"Expand this sentence into a descriptive paragraph of about {R.choice(EN_LEN)} words: {s}"))
        out.append(("en_expand", f"Begin with \"{s}\" and write a vivid scene."))
    for p in P0.EN_PERSON + EN_PERSON2:
        out.append(("en_person", f"Write a short biographical sketch of {p}."))
        out.append(("en_person", f"Describe one ordinary day in the life of {p}, in flowing prose."))
        out.append(("en_person", f"Write a quiet character study of {p}, seen through the eyes of a neighbour."))
        out.append(("en_person", f"Write a profile of {p} of about {R.choice(EN_LEN)} words, as for a local magazine."))
        out.append(("en_person", f"In the first person, let {p} talk about their work and life."))
        out.append(("en_person", f"Write a short story with {p} as the main character, including a turning point."))
    return out


def dev_sets():
    zh, en = [], []
    for e in ZH_DEV_DIARY2:
        zh += [("zh_diary", f"写一篇日记，记录{e}。"), ("zh_diary", f"以日记的形式写下{e}时的所见所感。")]
    for o, t in ZH_DEV_SPEECH2:
        zh += [("zh_speech", f"写一篇在{o}上的演讲稿，主题是“{t}”。"), ("zh_speech", f"为{o}准备一篇发言稿，围绕“{t}”展开。")]
    for a in ZH_DEV_TALE2:
        zh += [("zh_tale", f"写一个关于{a}的童话故事。"), ("zh_tale", f"给五岁的孩子讲一个睡前故事，主角是{a}。")]
    for s in ZH_DEV_SCENE2:
        zh += [("zh_sketch", f"用白描的手法写一写{s}，不要抒情议论，只写看到和听到的。"), ("zh_sketch", f"写一篇短小的速写：{s}。")]
    for e in EN_DEV_DIARY2:
        en += [("en_diary", f"Write a diary entry about {e}."), ("en_diary", f"Write a journal entry recording {e}, with honest detail.")]
    for o, t in EN_DEV_SPEECH2:
        en += [("en_speech", f"Write a speech for {o} on the theme of {t}."), ("en_speech", f"Draft a short address to be given at {o}, centred on {t}.")]
    for a in EN_DEV_TALE2:
        en += [("en_tale", f"Write a fairy tale about {a}."), ("en_tale", f"Tell a bedtime story for a five-year-old about {a}.")]
    for s in EN_DEV_SCENE2:
        en += [("en_sketch", f"Write a plain, observational sketch of {s}: only what is seen and heard, no commentary."),
               ("en_sketch", f"Write a short prose vignette: {s}.")]
    return zh, en


def main():
    tpl_src = open(sys.argv[1], encoding="utf-8").read().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    tpl = jinja2.Environment(loader=jinja2.BaseLoader()).from_string(tpl_src)

    def raise_exception(m):
        raise RuntimeError(m)

    def render(msgs, tools=None):
        return tpl.render(messages=msgs, tools=tools, add_generation_prompt=True, raise_exception=raise_exception, enable_thinking=False)

    p0_dir, out_dir = sys.argv[2], sys.argv[3]
    seen = set()
    for f in ("train.jsonl", "dev.jsonl", "topup.jsonl"):
        for l in open(os.path.join(p0_dir, f), encoding="utf-8"):
            seen.add(json.loads(l)["text"])
    n_dup = 0
    pools = collections.defaultdict(list)
    dev = {"zh": [], "en": []}

    def rec(split, cat, lang, fam, msgs, tools=None, n_predict=1024):
        nonlocal n_dup
        text = render(msgs, tools)
        if text in seen:
            n_dup += 1
            return None
        seen.add(text)
        return {"split": split, "cat": cat, "lang": lang, "family": fam, "src": "p1-original", "license": "team-original",
                "tmpl": "p1-v1", "n_predict": n_predict, "text": text}

    def prose_np():
        return 1280 if R.random() < 0.15 else 1024

    for fam, p in zh_train():
        r = rec("train", "prose_zh", "zh", fam, [{"role": "user", "content": p}], n_predict=prose_np())
        r and pools["prose_zh"].append(r)
    for fam, p in en_train():
        r = rec("train", "prose_en", "en", fam, [{"role": "user", "content": p}], n_predict=prose_np())
        r and pools["prose_en"].append(r)
    for i in range(60):
        t = R.choice(P0.ZH_TITLE + ZH_TITLE2)
        r = rec("train", "prose_zh", "zh", "zh_multiturn", [
            {"role": "user", "content": f"用两三句话写一写“{t}”给你的感觉。"},
            {"role": "assistant", "content": f"“{t}”让我想起很多安静的时刻，像一张褪色的照片，细节模糊了，温度却还在。"},
            {"role": "user", "content": R.choice(["很好，请把它扩展成一篇完整的散文。", "能不能换成第三人称，写成一个小故事？", "继续往下写，多写一些具体的细节。",
                                                  "请改写成一封信。", "把它写成一首散文诗，再配一段说明。"])}], n_predict=prose_np())
        r and pools["prose_zh"].append(r)
    for i in range(40):
        t = R.choice(P0.EN_TITLE + EN_TITLE2)
        r = rec("train", "prose_en", "en", "en_multiturn", [
            {"role": "user", "content": f"In two sentences, what does the title \"{t}\" make you think of?"},
            {"role": "assistant", "content": f"\"{t}\" suggests something small and familiar that carries a lot of memory. It feels quiet, a little sad, and warm."},
            {"role": "user", "content": R.choice(["Now turn that into a full personal essay.", "Write it as a short story instead.", "Expand it with concrete details.",
                                                  "Rewrite it as a letter.", "Make it a prose poem, then add a short note on it."])}], n_predict=prose_np())
        r and pools["prose_en"].append(r)
    for en, zh in P0.CODE_TASKS + CODE_TASKS3:
        for j, lg in enumerate(R.sample(P0.CODE_LANGS, 4)):
            if j < 2:
                r = rec("train", "code", "zh", "code_zh", [{"role": "user", "content": f"用 {lg} 实现：{zh}。给出完整代码和简要说明。"}], n_predict=768)
            else:
                r = rec("train", "code", "en", "code_en", [{"role": "user", "content": f"In {lg}, {en}. Give complete code and a short explanation."}], n_predict=768)
            r and pools["code"].append(r)
    for en, zh in P0.AGENT_ASK + AGENT_ASK2:
        for k, sfx in enumerate(["", " 请一步一步来。", " 先说你的计划。"]):
            r = rec("train", "agent", "zh", "agent_zh", [{"role": "user", "content": zh + sfx}], P0.TOOLS, n_predict=768)
            r and pools["agent"].append(r)
        for sfx in ("", " Think step by step."):
            r = rec("train", "agent", "en", "agent_en", [{"role": "user", "content": en + sfx}], P0.TOOLS, n_predict=768)
            r and pools["agent"].append(r)
    for fn, args, res, (qz, qe) in AGENT_RESULT2:
        for lang, q, sfxs in (("zh", qz, ["", " 请详细一点。", " 最后给一段总结。"]), ("en", qe, ["", " Please be thorough.", " End with a short summary."])):
            for sfx in sfxs:
                r = rec("train", "agent", lang, f"agent_{lang}_result3", [
                    {"role": "user", "content": q + sfx},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": fn, "arguments": args}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": res}], P0.TOOLS, n_predict=768)
                r and pools["agent"].append(r)
    zd, ed = dev_sets()
    for fam, p in zd:
        r = rec("dev", "prose_zh", "zh", fam, [{"role": "user", "content": p}], n_predict=1024)
        r and dev["zh"].append(r)
    for fam, p in ed:
        r = rec("dev", "prose_en", "en", fam, [{"role": "user", "content": p}], n_predict=1024)
        r and dev["en"].append(r)

    # interleave train by token quota: prose_zh 54%, prose_en 36%, code 5%, agent 5% (approx. by expected length)
    for k in pools:
        R.shuffle(pools[k])
    quota = {"prose_zh": 0.54, "prose_en": 0.36, "code": 0.05, "agent": 0.05}
    explen = {"prose_zh": 750, "prose_en": 700, "code": 500, "agent": 330}
    got = collections.Counter()
    order = []
    while any(pools.values()):
        tot = sum(got.values()) + 1
        k = min((k for k in pools if pools[k]), key=lambda k: got[k] / tot / quota[k])
        r = pools[k].pop()
        order.append(r)
        got[k] += explen[k]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "p1_train.jsonl"), "w", encoding="utf-8") as f:
        for i, r in enumerate(order):
            r["id"] = f"p{i:05d}"
            if i % 10 == 9:
                r["sampling"], r["seed"] = "t0.7p0.95", 20000 + i
            else:
                r["sampling"], r["seed"] = "greedy", 0
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # dev: top up P0 dev (44 zh / 30 en) to 120 / 120
    need = {"zh": 120 - 44, "en": 120 - 30}
    with open(os.path.join(out_dir, "p1_dev.jsonl"), "w", encoding="utf-8") as f:
        i = 0
        for lang in ("zh", "en"):
            R.shuffle(dev[lang])
            assert len(dev[lang]) >= need[lang], (lang, len(dev[lang]))
            for r in dev[lang][:need[lang]]:
                r["id"] = f"q{i:04d}"; r["sampling"], r["seed"] = "greedy", 0; i += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter(r["cat"] for r in order)
    print("train", len(order), dict(c), "dup_skipped", n_dup, "dev pool", {k: len(v) for k, v in dev.items()}, "dev need", need)


if __name__ == "__main__":
    main()
