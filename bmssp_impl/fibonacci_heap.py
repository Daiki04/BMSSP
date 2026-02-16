import math

class FibonacciNode:
    """
    フィボナッチヒープのノードを表すクラス。
    """
    def __init__(self, key, value):
        self.key = key          # 優先度（距離など）
        self.value = value      # 値（頂点IDなど）
        self.parent = None      # 親ノード
        self.child = None       # 子ノードの一つ
        self.left = self        # 左の兄弟ノード（双方向リスト）
        self.right = self       # 右の兄弟ノード（双方向リスト）
        self.degree = 0         # 次数（子の数）
        self.mark = False       # マーク（子が切り離されたか）

class FibonacciHeap:
    """
    フィボナッチヒープの実装。
    ダイクストラ法などのグラフアルゴリズムで使用される優先度付きキュー。
    
    主な操作の計算量:
    - insert: O(1)
    - get_min: O(1)
    - extract_min: O(log n) (amortized) - 正確には償却計算量
    - decrease_key: O(1) (amortized)
    """
    def __init__(self):
        self.min_node = None    # 最小キーを持つノードへのポインタ
        self.total_nodes = 0    # ノードの総数

    def insert(self, key, value):
        """
        新しいノードをヒープに挿入する。O(1)
        """
        node = FibonacciNode(key, value)
        if self.min_node is None:
            self.min_node = node
        else:
            self._insert_node_into_root_list(node)
            if node.key < self.min_node.key:
                self.min_node = node
        self.total_nodes += 1
        return node

    def get_min(self):
        """
        最小キーを持つノードの値を返す。O(1)
        """
        if self.min_node is None:
            return None
        return self.min_node.value

    def extract_min(self):
        """
        最小キーを持つノードを削除してその値を返す。O(log n) amortized
        """
        z = self.min_node
        if z is not None:
            # 最小ノードの子をルートリストに追加
            if z.child is not None:
                # 子を反復処理するためにリストに保存（リンク操作で構造が変わるため）
                children = [x for x in self._iterate(z.child)]
                for child in children:
                    self._insert_node_into_root_list(child)
                    child.parent = None
            
            # 最小ノードをルートリストから削除
            self._remove_node_from_root_list(z)
            
            if z == z.right:
                self.min_node = None
            else:
                self.min_node = z.right
                self._consolidate()
            
            self.total_nodes -= 1
            return z.value, z.key
        return None, None

    def decrease_key(self, node, new_key):
        """
        ノードのキーを小さい値に更新する。O(1) amortized
        """
        if new_key > node.key:
            raise ValueError("New key is greater than current key")
        
        node.key = new_key
        y = node.parent
        
        if y is not None and node.key < y.key:
            self._cut(node, y)
            self._cascading_cut(y)
        
        if node.key < self.min_node.key:
            self.min_node = node

    def is_empty(self):
        """
        ヒープが空かどうかを返す。
        """
        return self.min_node is None

    def _insert_node_into_root_list(self, node):
        """
        ノードをルートリスト（最小ノードの隣）に挿入する。
        """
        if self.min_node is None:
            self.min_node = node
            node.left = node
            node.right = node
        else:
            node.right = self.min_node.right
            node.left = self.min_node
            self.min_node.right.left = node
            self.min_node.right = node

    def _remove_node_from_root_list(self, node):
        """
        ノードをルートリストから削除する。
        """
        node.left.right = node.right
        node.right.left = node.left

    def _consolidate(self):
        """
        ルートリストの木を統合して、各次数につき最大1つの木にする。
        """
        max_degree = int(math.log(self.total_nodes) * 2) + 10 # 安全マージン
        A = [None] * max_degree
        
        nodes = [x for x in self._iterate(self.min_node)]
        for w in nodes:
            x = w
            d = x.degree
            while d < len(A) and A[d] is not None:
                y = A[d]
                if x.key > y.key:
                    x, y = y, x # xの方がキーが小さいように交換
                self._link(y, x)
                A[d] = None
                d += 1
            if d < len(A):
                A[d] = x
        
        self.min_node = None
        for i in range(len(A)):
            if A[i] is not None:
                if self.min_node is None:
                    self.min_node = A[i]
                    self.min_node.left = self.min_node
                    self.min_node.right = self.min_node
                else:
                    self._insert_node_into_root_list(A[i])
                    if A[i].key < self.min_node.key:
                        self.min_node = A[i]

    def _link(self, y, x):
        """
        yをxの子にする。
        """
        self._remove_node_from_root_list(y)
        y.parent = x
        if x.child is None:
            x.child = y
            y.right = y
            y.left = y
        else:
            y.right = x.child.right
            y.left = x.child
            x.child.right.left = y
            x.child.right = y
        x.degree += 1
        y.mark = False

    def _cut(self, x, y):
        """
        xをyの子から切り離し、ルートリストに追加する。
        """
        # xをyの子リストから削除
        if x == x.right:
            y.child = None
        else:
            x.left.right = x.right
            x.right.left = x.left
            if y.child == x:
                y.child = x.right
        y.degree -= 1
        
        # xをルートリストに追加
        self._insert_node_into_root_list(x)
        x.parent = None
        x.mark = False

    def _cascading_cut(self, y):
        """
        親ノードyがマークされていればカットを連鎖させる。
        """
        z = y.parent
        if z is not None:
            if not y.mark:
                y.mark = True
            else:
                self._cut(y, z)
                self._cascading_cut(z)

    def _iterate(self, head):
        """
        双方向リストを反復処理するヘルパー関数。
        """
        if head is None:
            return
        node = head
        while True:
            yield node
            node = node.right
            if node == head:
                break
