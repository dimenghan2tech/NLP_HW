import streamlit as st
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec, FastText
from gensim.downloader import load
import plotly.graph_objects as go
import re
import warnings
warnings.filterwarnings('ignore')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)

st.set_page_config(
    page_title="语义分析综合测试平台",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .module-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid #1E88E5;
    }
    .result-box {
        background-color: #e3f2fd;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 1rem;
    }
    .highlight {
        color: #1E88E5;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🔍 语义分析综合测试平台</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">集成 TF-IDF/LSA、Word2Vec、GloVe、FastText 四种分布式语义表示模型</p>', unsafe_allow_html=True)

DEFAULT_TEXT = """
Natural language processing (NLP) is a subfield of linguistics, computer science, and artificial intelligence 
concerned with the interactions between computers and human language. It focuses on programming computers to 
process and analyze large amounts of natural language data. The result is a computer capable of understanding 
the contents of documents, including the contextual nuances of the language within them. 

Deep learning is a type of machine learning that trains a computer to perform human-like tasks, such as 
recognizing speech, identifying images or making predictions. Instead of organizing data to run through 
predetermined equations, deep learning sets up basic parameters about the data and trains the computer to 
learn on its own by recognizing patterns using many layers of processing.

Word embeddings are dense vector representations of words in a continuous vector space. These representations 
capture semantic relationships between words based on their usage in large text corpora. Word2Vec, developed by 
Mikolov and colleagues at Google, was one of the first successful methods to learn word embeddings using 
neural networks. It uses two different model architectures: Continuous Bag of Words (CBOW) and Skip-Gram.

GloVe is another popular method for learning word vectors. Unlike Word2Vec which is based on neural networks, 
GloVe is based on matrix factorization methods. It constructs a global word co-occurrence matrix from the 
corpus and then factorizes this matrix to obtain word vectors. This approach combines the benefits of local 
context like Word2Vec with global corpus statistics.

FastText extends Word2Vec by treating each word as composed of character n-grams. This allows FastText to 
learn representations for rare words and out-of-vocabulary (OOV) words by aggregating character n-gram 
embeddings. For example, the word reading would be represented by the sum of embeddings of n-grams 
like rea, ead, adi, din, ing, etc.
"""

@st.cache_resource
def load_glove_model():
    try:
        return load('glove-twitter-25')
    except Exception as e:
        st.warning(f"无法加载GloVe模型: {e}")
        return None

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    sentences = sent_tokenize(text)
    processed_sentences = []
    for sent in sentences:
        tokens = word_tokenize(sent)
        tokens = [t for t in tokens if t not in stopwords.words('english') and len(t) > 2]
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
        if tokens:
            processed_sentences.append(tokens)
    return sentences, processed_sentences

def preprocess_for_tfidf(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    sentences = sent_tokenize(text)
    processed = []
    for sent in sentences:
        tokens = word_tokenize(sent)
        tokens = [t for t in tokens if t not in stopwords.words('english') and len(t) > 2]
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
        processed.append(' '.join(tokens))
    return sentences, processed

def run_tfidf_lsa(sentences, processed_sentences):
    if not processed_sentences:
        return None, None, None, None, None

    vectorizer = TfidfVectorizer(max_features=100, max_df=0.95, min_df=1)
    tfidf_matrix = vectorizer.fit_transform(processed_sentences)

    feature_names = vectorizer.get_feature_names_out()

    lsa = TruncatedSVD(n_components=min(5, len(sentences) - 1, len(feature_names)), random_state=42)
    lsa_matrix = lsa.fit_transform(tfidf_matrix)

    terms_per_topic = {}
    for idx, components in enumerate(lsa.components_):
        top_indices = np.argsort(np.abs(components))[-10:][::-1]
        terms_per_topic[f"Topic {idx + 1}"] = [feature_names[i] for i in top_indices]

    return tfidf_matrix, feature_names, lsa, lsa_matrix, terms_per_topic

def run_word2vec(processed_sentences, sg=0, window=5, vector_size=100, epochs=100):
    if not processed_sentences:
        return None

    model = Word2Vec(
        sentences=processed_sentences,
        vector_size=vector_size,
        window=window,
        min_count=1,
        workers=4,
        epochs=epochs,
        sg=sg
    )
    return model

def run_fasttext(processed_sentences):
    if not processed_sentences:
        return None

    model = FastText(vector_size=100, window=5, min_count=1, workers=4, epochs=100)
    model.build_vocab(processed_sentences)
    model.train(processed_sentences, total_examples=model.corpus_count, epochs=100)
    return model

def get_analogy(glove_model, word_a, word_b, word_c, topn=5):
    try:
        if word_a not in glove_model or word_b not in glove_model or word_c not in glove_model:
            return None, "部分词语不在词表中"

        vec = glove_model[word_b] - glove_model[word_a] + glove_model[word_c]

        similar_words = glove_model.similar_by_vector(vec, topn=topn + 3)

        result = []
        for word, sim in similar_words:
            if word not in [word_a, word_b, word_c]:
                result.append((word, sim))
            if len(result) >= topn:
                break

        return result, None
    except Exception as e:
        return None, str(e)

def get_char_ngrams(word, n=3):
    char_ngrams = []
    word_padded = '<' + word.lower() + '>'
    for i in range(len(word_padded) - n + 1):
        ngram = word_padded[i:i+n]
        char_ngrams.append(ngram)
    return char_ngrams

def main():
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 TF-IDF / LSA",
        "🔤 Word2Vec 相似度",
        "🧮 GloVe 词类比",
        "🏷️ FastText OOV"
    ])

    with tab1:
        st.markdown("### TF-IDF / LSA 分析模块")
        st.markdown("TF-IDF (词频-逆文档频) 用于计算词语在文档中的重要性，LSA (潜在语义分析) 通过 SVD 降维发现文档间的语义结构。")

        with st.expander("ℹ️ 算法说明", expanded=False):
            st.markdown("""
            **TF-IDF 原理**:
            - TF(t,d) = 词语t在文档d中出现的次数 / 文档d的总词数
            - IDF(t) = log(总文档数 / 包含词语t的文档数)
            - TF-IDF(t,d) = TF(t,d) × IDF(t)

            **LSA 原理**:
            - 构建文档-词矩阵
            - 使用 SVD 分解: A = USigmaV^T
            - 取最大的k个奇异值进行降维
            - 发现潜在语义结构
            """)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("#### 📝 输入文本")
            text_input = st.text_area(
                "请输入英文文本 (500-1000词效果更佳):",
                value=DEFAULT_TEXT,
                height=300,
                key="tfidf_text"
            )

            if st.button("🚀 开始分析", type="primary", key="tfidf_btn"):
                if len(text_input.strip()) < 50:
                    st.error("文本过短，请输入至少50个单词")
                else:
                    st.session_state['tfidf_ready'] = True

        with col2:
            if st.session_state.get('tfidf_ready', False):
                text = text_input
                sentences, processed = preprocess_for_tfidf(text)

                st.markdown(f"✅ 文本预处理完成: {len(sentences)} 个句子")

                tfidf_matrix, feature_names, lsa, lsa_matrix, terms_per_topic = run_tfidf_lsa(sentences, processed)

                if tfidf_matrix is not None:
                    st.markdown("#### 📊 TF-IDF 权重矩阵")
                    st.markdown(f"矩阵维度: {tfidf_matrix.shape[0]} 句子 × {tfidf_matrix.shape[1]} 词汇")
                    df_tfidf = pd.DataFrame(
                        tfidf_matrix.toarray(),
                        columns=feature_names[:min(20, len(feature_names))],
                        index=[f"句{i+1}" for i in range(min(tfidf_matrix.shape[0], 10))]
                    )
                    st.dataframe(df_tfidf.style.background_gradient(cmap='YlOrRd'), use_container_width=True)

                    st.markdown("#### 🎯 Top 5 关键词 (TF-IDF 权重最高)")
                    top_5 = sorted(
                        [(col, tfidf_matrix[:, i].toarray().max()) for i, col in enumerate(feature_names)],
                        key=lambda x: x[1], reverse=True
                    )[:5]
                    for rank, (word, score) in enumerate(top_5, 1):
                        st.markdown(f"**{rank}. {word}** (权重: {score:.4f})")

                    st.markdown("#### 📉 LSA 奇异值分析")
                    fig = go.Figure()
                    singular_values = lsa.singular_values_
                    fig.add_trace(go.Bar(
                        x=[f"Topic {i+1}" for i in range(len(singular_values))],
                        y=singular_values,
                        marker_color='steelblue'
                    ))
                    fig.update_layout(
                        title="各主题的奇异值",
                        xaxis_title="主题",
                        yaxis_title="奇异值"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    st.markdown("#### 📋 LSA 主题词分布")
                    for topic, words in terms_per_topic.items():
                        st.markdown(f"**{topic}**: {', '.join(words)}")

                    st.markdown("#### 🔢 文档-主题矩阵 (前5个句子)")
                    n_topics = lsa_matrix.shape[1]
                    df_doc_topic = pd.DataFrame(
                        lsa_matrix[:5],
                        columns=[f"Topic {i+1}" for i in range(n_topics)],
                        index=[f"句{i+1}" for i in range(5)]
                    )
                    st.dataframe(df_doc_topic.style.background_gradient(cmap='Blues'), use_container_width=True)

                    st.markdown("#### 🗺️ 词汇 2D 空间可视化 (LSA降维)")
                    vocab_vectors = lsa.components_.T
                    vocab_2d = vocab_vectors[:, :2]
                    df_vocab_2d = pd.DataFrame(
                        vocab_2d[:min(50, len(feature_names))],
                        columns=["维度1", "维度2"],
                        index=feature_names[:min(50, len(feature_names))]
                    )
                    fig_scatter = go.Figure()
                    fig_scatter.add_trace(go.Scatter(
                        x=df_vocab_2d["维度1"],
                        y=df_vocab_2d["维度2"],
                        mode='markers+text',
                        marker=dict(size=10, color='steelblue'),
                        text=df_vocab_2d.index,
                        textposition="top center"
                    ))
                    fig_scatter.update_layout(
                        title="词汇在2D语义空间的分布 (LSA降维)",
                        xaxis_title="LSA 维度 1",
                        yaxis_title="LSA 维度 2",
                        height=500
                    )
                    st.plotly_chart(fig_scatter, use_container_width=True)

                    st.info("💡 **观察**：同现频率高的词语（如主语和相关动词）应该在2D空间中距离较近")
                else:
                    st.warning("无法处理文本，请确保输入有效的英文文本")
            else:
                st.info("👈 请在左侧输入文本后点击「开始分析」")

    with tab2:
        st.markdown("### Word2Vec 训练与对比 (CBOW vs Skip-Gram)")
        st.markdown("Word2Vec 通过神经网络学习词语的分布式表示，支持 CBOW 和 Skip-Gram 两种架构。")

        with st.expander("ℹ️ 算法说明", expanded=False):
            st.markdown("""
            **Skip-Gram 原理**:
            - 输入中心词，预测上下文词
            - 目标：最大化 log p(context|word)
            - 适合大型语料库

            **CBOW 原理**:
            - 输入上下文词，预测中心词
            - 目标：最大化 p(word|context)
            - 训练速度更快，适合小型语料库

            **相似度计算**:
            - 使用余弦相似度: cos(u,v) = (u·v) / (||u|| ||v||)
            """)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("#### 📝 训练配置")
            text_input = st.text_area(
                "输入英文文本用于训练 Word2Vec:",
                value=DEFAULT_TEXT,
                height=180,
                key="w2v_text"
            )

            st.markdown("**模型架构选择:**")
            arch_option = st.radio(
                "选择 Word2Vec 架构:",
                options=["CBOW (sg=0)", "Skip-Gram (sg=1)"],
                index=0,
                horizontal=True,
                key="w2v_arch"
            )
            sg_value = 0 if "CBOW" in arch_option else 1

            window_size = st.slider(
                "上下文窗口大小 (window):",
                min_value=2,
                max_value=10,
                value=5,
                key="w2v_window"
            )

            query_word = st.text_input("🔍 查询词语:", value="language", key="w2v_query")

            if st.button("🚀 训练并查询", type="primary", key="w2v_btn"):
                if len(text_input.strip()) < 50:
                    st.error("文本过短，请输入至少50个单词")
                else:
                    st.session_state['w2v_ready'] = True

        with col2:
            if st.session_state.get('w2v_ready', False):
                text = text_input
                query = query_word
                sg = sg_value
                window = window_size

                sentences, processed = preprocess_text(text)

                arch_name = "CBOW" if sg == 0 else "Skip-Gram"
                st.markdown(f"✅ 训练完成! 词典大小: {len(set([w for s in processed for w in s]))} 词")
                st.markdown(f"📋 当前配置: **{arch_name}**, window={window}")

                model = run_word2vec(processed, sg=sg, window=window)

                if query in model.wv:
                    st.markdown(f"#### 🎯 与「{query}」余弦相似度最高的 5 个词:")

                    similar = model.wv.most_similar(query, topn=5)
                    df_similar = pd.DataFrame(similar, columns=["词语", "余弦相似度"])
                    df_similar["余弦相似度"] = df_similar["余弦相似度"].round(4)

                    for idx, row in df_similar.iterrows():
                        emoji = "🔴" if row["余弦相似度"] > 0.8 else ("🟠" if row["余弦相似度"] > 0.6 else "🟡")
                        st.markdown(f"{emoji} **{row['词语']}** — {row['余弦相似度']:.4f}")

                    st.markdown("#### 📊 相似度可视化")
                    try:
                        words_to_plot = [query] + [w for w, _ in similar[:8]]
                        vectors = [model.wv[w] for w in words_to_plot]

                        tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, len(words_to_plot)-1))
                        vectors_2d = tsne.fit_transform(np.array(vectors))

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=vectors_2d[:, 0],
                            y=vectors_2d[:, 1],
                            mode='markers+text',
                            marker=dict(size=15, color=range(len(words_to_plot)), colorscale='Viridis'),
                            text=words_to_plot,
                            textposition="top center"
                        ))
                        fig.update_layout(
                            title=f"「{query}」及其相似词的2D投影 (t-SNE)",
                            xaxis_title="t-SNE 维度1",
                            yaxis_title="t-SNE 维度2",
                            height=400
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.info("可视化需要更多词语支持")

                    st.markdown("#### 🔬 词类比测试")
                    test_cases = [
                        ("word", "word", "embedding", "deep", "learning"),
                    ]

                    for w1, w2, w3, w4, w5 in test_cases:
                        if all(w in model.wv for w in [w1, w2, w3, w4, w5]):
                            result = model.wv.most_similar(positive=[w4, w5], negative=[w1], topn=3)
                            st.markdown(f"**{w4} - {w1} + {w2} ≈ {result[0][0]}** (相似度: {result[0][1]:.4f})")
                else:
                    st.warning(f"查询词「{query}」不在训练词汇中")
            else:
                st.info("👈 配置参数后点击「训练并查询」")

        st.info("💡 **观察任务**：切换 CBOW 和 Skip-Gram 架构，观察同一查询词的 Top 5 相似词是否发生变化")

    with tab3:
        st.markdown("### GloVe 预训练模型与词类比 (A - B + C)")
        st.markdown("GloVe (Global Vectors) 结合全局词共现统计与局部上下文，学习词语的向量表示。")

        with st.expander("ℹ️ 算法说明", expanded=False):
            st.markdown("""
            **GloVe 原理**:
            - 构建词共现矩阵 X, 其中 X_ij 表示词j在词i上下文中出现的次数
            - 目标函数: J = Σ f(X_ij)(w_i·w_j + b_i + b_j - log X_ij)^2
            - f(X) 是加权函数, 限制高频词的权重

            **词类比原理**:
            - king - man + woman ≈ queen
            - 向量运算捕捉语义关系
            - Result = Vector(A) - Vector(B) + Vector(C)
            """)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("#### 📚 预训练 GloVe 模型")
            st.info("使用 gensim 内置的 glove-twitter-25 模型 (轻量级)")

            with st.spinner("加载 GloVe 模型中..."):
                glove_model = load_glove_model()

            if glove_model is not None:
                st.success(f"✅ GloVe 模型加载成功! 词典大小: {len(glove_model)}")

            st.markdown("#### 🔬 词类比计算器 (Word Analogy)")

            st.markdown("**经典类比案例 (课件 P65)**:")
            st.markdown("| A (目标) | B (参考1) | C (参考2) | 预期结果 |")
            st.markdown("|---------|---------|---------|---------|")
            st.markdown("| king | man | woman | queen |")
            st.markdown("| beijing | china | japan | tokyo |")
            st.markdown("| paris | france | china | beijing |")

            st.markdown("**输入 A, B, C 计算: B - A + C ≈ ?**")

            word_a = st.text_input("词语 A (king):", value="king", key="glove_a")
            word_b = st.text_input("词语 B (man):", value="man", key="glove_b")
            word_c = st.text_input("词语 C (woman):", value="woman", key="glove_c")

            if st.button("🧮 执行词类比", type="primary", key="glove_btn"):
                if glove_model is None:
                    st.error("GloVe 模型未加载")
                else:
                    st.session_state['glove_ready'] = True

            st.markdown("---")
            st.markdown("#### 🔗 双词相似度计算")

            word1 = st.text_input("词语 1:", value="king", key="sim_word1")
            word2 = st.text_input("词语 2:", value="queen", key="sim_word2")

            if st.button("📊 计算相似度", type="secondary", key="sim_btn"):
                if glove_model is None:
                    st.error("GloVe 模型未加载")
                elif word1 not in glove_model or word2 not in glove_model:
                    st.warning("⚠️ 请确保两个词都在词表中")
                else:
                    sim_score = cosine_similarity([glove_model[word1]], [glove_model[word2]])[0][0]
                    st.session_state['sim_score'] = sim_score
                    st.session_state['sim_ready'] = True

        with col2:
            if st.session_state.get('glove_ready', False) and glove_model is not None:
                w_a = word_a
                w_b = word_b
                w_c = word_c

                result, error = get_analogy(glove_model, w_a, w_b, w_c, topn=5)

                st.markdown("#### 📐 词类比计算结果")
                st.markdown(f"**公式**: `{w_b} - {w_a} + {w_c} ≈ ?`")

                if error:
                    st.warning(f"⚠️ {error}")
                else:
                    st.markdown(f"✅ **预测结果**: **{result[0][0]}** (相似度: {result[0][1]:.4f})")

                    st.markdown("#### 📊 Top 5 候选词")
                    df_result = pd.DataFrame(result, columns=["预测词语", "余弦相似度"])
                    df_result["余弦相似度"] = df_result["余弦相似度"].round(4)
                    st.dataframe(df_result, use_container_width=True)

                    st.markdown("#### 🧪 向量验证")
                    v_b = glove_model[w_b]
                    v_a = glove_model[w_a]
                    v_c = glove_model[w_c]
                    v_result = glove_model[result[0][0]]

                    computed = v_b - v_a + v_c
                    similarity = cosine_similarity([computed], [v_result])[0][0]

                    st.markdown(f"**向量一致性验证**: {similarity:.4f}")

                    if similarity > 0.7:
                        st.success("✅ 类比结果可靠!")
                    elif similarity > 0.5:
                        st.warning("⚠️ 类比结果一般")
                    else:
                        st.error("❌ 类比结果不可靠")

                    if result[0][0].lower() == 'queen':
                        st.balloons()

            st.markdown("---")

            if st.session_state.get('sim_ready', False) and glove_model is not None:
                w1 = word1
                w2 = word2
                sim = st.session_state.get('sim_score', 0)

                st.markdown(f"#### 📏 相似度结果")
                st.markdown(f"**{w1}** 与 ** {w2}** 的余弦相似度:")
                st.markdown(f"# {sim:.4f}")

                if sim > 0.8:
                    st.success("✅ 语义高度相似")
                elif sim > 0.5:
                    st.info("📝 中等相似度")
                else:
                    st.warning("❌ 语义相关性较弱")

            st.info("💡 **观察任务**：尝试 'man:women :: king:?' (A=king, B=man, C=woman)，验证是否为 queen。尝试国家-首都类比 (Paris - France + China)")

        st.markdown("**更多类比示例**:")
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            st.markdown("📍 国家-首都:")
            st.markdown("- Paris - France + China")
            st.markdown("- Berlin - Germany + Italy")
            st.markdown("- Tokyo - Japan + Korea")
        with col_p2:
            st.markdown("👨‍👩‍👧 性别类比:")
            st.markdown("- brother - sister + girl")
            st.markdown("- actor - actress + waitress")
            st.markdown("- man - woman + goddess")
        with col_p3:
            st.markdown("📚 时态变化:")
            st.markdown("- walking - walk + run")
            st.markdown("- better - good + bad")
            st.markdown("- strongest - strong + tall")

    with tab4:
        st.markdown("### FastText 子词特征与句向量 (Sent2Vec)")
        st.markdown("FastText 通过字符级 n-gram 处理未登录词，Sent2Vec 通过平均池化生成句向量。")

        with st.expander("ℹ️ 算法说明", expanded=False):
            st.markdown("""
            **FastText 原理**:
            - 每个词表示为字符 n-gram 的集合
            - 例如 "apple" 的 3-gram: app, ppl, ple
            - 词向量 = 所有 n-gram 向量的平均值

            **Sent2Vec 原理**:
            - Vs = (1/|R(s)|) × Σw∈R(s) vw
            - 句子向量 = 句子中所有词向量的均值
            - 捕捉全局语义信息

            **OOV 处理能力**:
            - 即使词不在词表中，只要其 n-gram 子词在训练集中出现
            - 就可以通过聚合子词向量来构建词向量
            """)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("#### 📝 训练配置")
            text_input = st.text_area(
                "输入英文文本训练 FastText:",
                value=DEFAULT_TEXT,
                height=150,
                key="ft_text"
            )

            st.markdown("#### 🔤 OOV 拼写错误测试")
            st.info("Word2Vec 无法处理 OOV，FastText 可通过子词处理")

            oov_word = st.text_input(
                "输入拼写错误的单词 (如 'computeer'):",
                value="computeer",
                key="ft_oov"
            )

            if st.button("🚀 训练并分析", type="primary", key="ft_btn"):
                if len(text_input.strip()) < 50:
                    st.error("文本过短，请输入至少50个单词")
                else:
                    st.session_state['ft_ready'] = True

            st.markdown("---")
            st.markdown("#### 📝 Sent2Vec 句向量相似度")
            st.markdown("输入两个句子，计算它们的语义相似度:")

            sentence1 = st.text_input(
                "句子 1:",
                value="Deep learning is a type of machine learning.",
                key="sent1"
            )

            sentence2 = st.text_input(
                "句子 2:",
                value="Neural networks enable computers to learn from data.",
                key="sent2"
            )

            if st.button("📊 计算句向量相似度", type="secondary", key="sent_btn"):
                if len(sentence1.strip()) < 5 or len(sentence2.strip()) < 5:
                    st.error("请输入有效的句子")
                else:
                    st.session_state['sent_ready'] = True

        with col2:
            if st.session_state.get('ft_ready', False):
                text = text_input
                oov_word = oov_word

                sentences, processed = preprocess_text(text)

                ft_model = run_fasttext(processed)
                w2v_model = run_word2vec(processed)

                st.markdown(f"✅ FastText 训练完成!")

                st.markdown(f"#### 🔍 OOV 测试: 「{oov_word}」")

                char_ngrams = get_char_ngrams(oov_word, n=3)

                st.markdown("**字符级 n-gram 分解 (3-gram):**")
                st.code(" + ".join(char_ngrams))

                st.markdown("#### ⚔️ Word2Vec vs FastText OOV 对比")

                col_w, col_f = st.columns(2)

                with col_w:
                    st.markdown("**Word2Vec 结果:**")
                    try:
                        similar_w2v = w2v_model.wv.most_similar(oov_word, topn=5)
                        st.success(f"✅ 相似词: {similar_w2v[0][0]}")
                    except KeyError:
                        st.error("❌ KeyError: 未登录词 (OOV)")

                with col_f:
                    st.markdown("**FastText 结果:**")
                    try:
                        similar_ft = ft_model.wv.most_similar(oov_word, topn=5)
                        st.success(f"✅ 相似词: {similar_ft[0][0]}")
                        st.markdown("通过子词聚合计算向量")
                    except KeyError:
                        st.info("🔄 尝试子词聚合...")
                        words_with_ngrams = set()
                        for ngram in char_ngrams[:3]:
                            for word in ft_model.wv:
                                if ngram in word:
                                    words_with_ngrams.add(word)
                        if words_with_ngrams:
                            relevant_words = list(words_with_ngrams)[:50]
                            vectors = [ft_model.wv[w] for w in relevant_words]
                            test_vec = np.mean(vectors, axis=0)
                            similar_ft = ft_model.wv.similar_by_vector(test_vec, topn=3)
                            st.success(f"✅ 基于子词聚合: {similar_ft[0][0]}")

                st.markdown("#### 📊 子词匹配统计")
                matched_ngrams = []
                for ngram in char_ngrams:
                    count = sum(1 for word in ft_model.wv if ngram in word)
                    if count > 0:
                        matched_ngrams.append((ngram, count))

                if matched_ngrams:
                    df_ngram = pd.DataFrame(matched_ngrams, columns=["子词", "匹配词数"])
                    st.dataframe(df_ngram, use_container_width=True)
                else:
                    st.warning("没有找到匹配的子词")

                st.markdown("#### 📝 词形变化测试")
                test_pairs = [
                    ("learning", "learned"),
                    ("language", "linguistic"),
                    ("computer", "computing")
                ]
                for w1, w2 in test_pairs:
                    if w1 in ft_model.wv and w2 in ft_model.wv:
                        sim = ft_model.wv.similarity(w1, w2)
                        st.markdown(f"- {w1} vs {w2}: {sim:.4f}")

            st.markdown("---")

            if st.session_state.get('sent_ready', False):
                sent1 = sentence1
                sent2 = sentence2

                ft_model = st.session_state.get('ft_model') if 'ft_model' in st.session_state else None
                if not ft_model:
                    _, processed = preprocess_text(text_input)
                    ft_model = run_fasttext(processed)
                    st.session_state['ft_model'] = ft_model

                def get_sentence_vector(sent, model):
                    tokens = word_tokenize(sent.lower())
                    tokens = [t for t in tokens if t in model.wv]
                    if not tokens:
                        return None
                    vectors = [model.wv[t] for t in tokens]
                    return np.mean(vectors, axis=0)

                vec1 = get_sentence_vector(sent1, ft_model)
                vec2 = get_sentence_vector(sent2, ft_model)

                if vec1 is not None and vec2 is not None:
                    sent_sim = cosine_similarity([vec1], [vec2])[0][0]

                    st.markdown("#### 📊 句向量相似度结果")
                    st.markdown(f"**句子1**: {sent1[:50]}...")
                    st.markdown(f"**句子2**: {sent2[:50]}...")
                    st.markdown(f"**余弦相似度**: {sent_sim:.4f}")

                    if sent_sim > 0.8:
                        st.success("✅ 语义高度相似")
                    elif sent_sim > 0.5:
                        st.info("📝 中等相似度")
                    else:
                        st.warning("❌ 语义相关性较弱")

                    tokens1 = [t for t in word_tokenize(sent1.lower()) if t in ft_model.wv]
                    tokens2 = [t for t in word_tokenize(sent2.lower()) if t in ft_model.wv]
                    common = set(tokens1) & set(tokens2)

                    st.markdown(f"**共同词汇**: {', '.join(common) if common else '无'}")
                else:
                    st.error("句子中没有词汇在词表中")
            else:
                st.info("👈 输入文本和句子后点击相应按钮")

        st.info("💡 **观察任务**：验证 FastText 处理拼写错误 (如 'computeer') 的鲁棒性；观察句向量均值法如何判断句子语义相似度")

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>语义分析综合测试平台 | Natural Language Processing Lab</p>
        <p style="font-size: 0.9rem;">基于 Streamlit + Gensim + Scikit-learn + NLTK</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
