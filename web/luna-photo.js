"use strict";

const lunaPhoto = (() => {
    function open() {
        return new Promise((resolve, reject) => {
            const request = indexedDB.open("serein-luna", 1);
            request.onupgradeneeded = () => request.result.createObjectStore("photos");
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
    }

    async function storePhoto(key, payload) {
        const db = await open();
        try {
            await new Promise((resolve, reject) => {
                const tx = db.transaction("photos","readwrite");
                const store = tx.objectStore("photos");
                tx.oncomplete = resolve;
                tx.onabort = () => reject(tx.error);
                const saved = store.openCursor();
                saved.onsuccess = () => {
                    const cursor = saved.result;
                    if (!cursor) return;
                    if (cursor.value.expires < Date.now()) cursor.delete();
                    cursor.continue();
                };
                store.put({...payload,expires:Date.now()+15*60*1000},key);
            });
        } finally { db.close(); }
    }

    async function takePhoto(key) {
        const db = await open();
        try {
            return await new Promise((resolve, reject) => {
                const tx = db.transaction("photos","readwrite");
                const store = tx.objectStore("photos");
                const get = store.get(key);
                tx.oncomplete = () => resolve(get.result?.expires > Date.now() ? get.result : null);
                tx.onabort = () => reject(tx.error);
                store.delete(key);
            });
        } finally { db.close(); }
    }

    return {storePhoto,takePhoto};
})();
