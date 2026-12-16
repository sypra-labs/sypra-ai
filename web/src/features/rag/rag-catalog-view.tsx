import { Card } from '../../shared/primitives';
import type { Chat, Collection } from '../../shared/types';

type Props = { collections: Collection[]; chats: Chat[]; openEditor: (collection?: Collection) => void; loadLibrary: (collection: Collection) => void; createRAGChat: (collectionID: string) => void; openChat: (chat: Chat) => void };

export function RagCatalogView({ collections, chats, openEditor, loadLibrary, createRAGChat, openChat }: Props) {
  return (<><Card title="RAG collections">
        <p className="hint">
          Collections are local knowledge sources. Add or edit their documents
          in an overlay; choose one before a chat begins to keep retrieval
          reproducible.
        </p>
        {collections.length ? (
          <div className="rag-catalog-list">
            {collections.map((collection) => {
              const relatedChats = chats.filter(
                (chat) => chat.collectionId === collection.id,
              );
              return (
                <article className="rag-catalog-item" key={collection.id}>
                  <div>
                    <h3>{collection.name}</h3>
                    <p>
                      {collection.documentCount} documents ·{" "}
                      {collection.embeddingModel || "Local embeddings"}
                    </p>
                  </div>
                  <div className="rag-catalog-meta">
                    <span>{relatedChats.length} related chats</span>
                    <span>
                      {collection.chunkSize}{" "}
                      {collection.chunkUnit || "character"} target chunks
                    </span>
                  </div>
                  {!collection.chunkUnit && (
                    <p className="hint">
                      Legacy character-based index. Re-upload documents to
                      rebuild it with transformer embeddings and token chunks.
                    </p>
                  )}
                  <div className="rag-catalog-actions">
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => openEditor(collection)}
                    >
                      Add documents
                    </button>
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => void loadLibrary(collection)}
                    >
                      Document library
                    </button>
                    <button
                      type="button"
                      onClick={() => void createRAGChat(collection.id)}
                    >
                      New RAG chat
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        ) : (
          <p className="empty">
            No RAG collections yet. Use the + button beside RAGs to create one.
          </p>
        )}
      </Card>
      <Card title="Chats using RAG">
        {chats.filter((chat) => chat.collectionId).length ? (
          <div className="rag-related-chats">
            {chats
              .filter((chat) => chat.collectionId)
              .map((chat) => {
                const collection = collections.find(
                  (item) => item.id === chat.collectionId,
                );
                return (
                  <button
                    type="button"
                    key={chat.id}
                    onClick={() => void openChat(chat)}
                  >
                    <span>{chat.title}</span>
                    <small>
                      {collection?.name || "Deleted RAG collection"}
                    </small>
                  </button>
                );
              })}
          </div>
        ) : (
          <p className="empty">No chats are bound to a RAG collection yet.</p>
        )}
      </Card></>);
}
